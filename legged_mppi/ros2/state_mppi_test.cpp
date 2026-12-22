// StateMPPI with in-memory joint/IMU interfaces: no hardware plugin, SDK or controller manager.
#include <ocs2_quadruped_controller/FSM/StateMPPI.h>
#include <hardware_interface/handle.hpp>
#include <hardware_interface/loaned_command_interface.hpp>
#include <hardware_interface/loaned_state_interface.hpp>
#include <rclcpp/rclcpp.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

using ocs2::legged_robot::MppiStateConfig;
using ocs2::legged_robot::StateMPPI;
using namespace std::chrono_literals;

namespace
{
    void check(bool value, const std::string& message)
    {
        if (!value) throw std::runtime_error(message);
    }

    void near(double a, double b, const std::string& message, double tol = 1e-9)
    {
        if (std::abs(a - b) > tol)
            throw std::runtime_error(message + ": " + std::to_string(a) + " != " + std::to_string(b));
    }

    // Controller (real Go2 yaml) order FL, FR, RL, RR; the planner publishes FR, FL, RR, RL.
    const std::vector<std::string> kControllerJoints = {
        "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
        "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint", "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint"};
    const std::vector<std::string> kPlannerJoints = {
        "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint", "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
        "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint"};
    const std::array<double, 3> kStand = {0.0, 0.785398, -1.5708};

    struct Rig
    {
        static constexpr size_t n = 12;
        std::array<double, n> position{}, velocity{}, effort{};
        std::array<std::array<double, n>, 5> command{}; // effort, position, velocity, kp, kd
        std::array<double, 10> imu{1.0, 0.0, 0.0, 0.0};
        std::deque<hardware_interface::StateInterface> state_handles;
        std::deque<hardware_interface::CommandInterface> command_handles;
        std::deque<hardware_interface::LoanedStateInterface> loaned_states;
        std::deque<hardware_interface::LoanedCommandInterface> loaned_commands;
        CtrlInterfaces interfaces;

        Rig()
        {
            const auto add_state = [this](const std::string& prefix, const std::string& name, double* value,
                                          auto& target)
            {
                state_handles.emplace_back(prefix, name, value);
                loaned_states.emplace_back(state_handles.back());
                target.emplace_back(loaned_states.back());
            };
            const std::array<std::string, 5> command_names = {"effort", "position", "velocity", "kp", "kd"};
            const std::array<decltype(&interfaces.joint_torque_command_interface_), 5> command_lists = {
                &interfaces.joint_torque_command_interface_, &interfaces.joint_position_command_interface_,
                &interfaces.joint_velocity_command_interface_, &interfaces.joint_kp_command_interface_,
                &interfaces.joint_kd_command_interface_};
            for (size_t i = 0; i < n; ++i)
            {
                position[i] = kStand[i % 3];
                for (size_t c = 0; c < 5; ++c)
                {
                    command_handles.emplace_back(kControllerJoints[i], command_names[c], &command[c][i]);
                    loaned_commands.emplace_back(command_handles.back());
                    command_lists[c]->emplace_back(loaned_commands.back());
                }
                add_state(kControllerJoints[i], "position", &position[i], interfaces.joint_position_state_interface_);
                add_state(kControllerJoints[i], "velocity", &velocity[i], interfaces.joint_velocity_state_interface_);
                add_state(kControllerJoints[i], "effort", &effort[i], interfaces.joint_effort_state_interface_);
            }
            const std::array<std::string, 10> imu_names = {
                "orientation.w", "orientation.x", "orientation.y", "orientation.z", "angular_velocity.x",
                "angular_velocity.y", "angular_velocity.z", "linear_acceleration.x", "linear_acceleration.y",
                "linear_acceleration.z"};
            for (size_t k = 0; k < imu.size(); ++k)
                add_state("imu_sensor", imu_names[k], &imu[k], interfaces.imu_state_interface_);
        }

        [[nodiscard]] double kp(size_t i) const { return command[3][i]; }
        [[nodiscard]] double kd(size_t i) const { return command[4][i]; }
        [[nodiscard]] double q(size_t i) const { return command[1][i]; }
    };

    size_t controllerIndex(const std::string& name)
    {
        for (size_t i = 0; i < kControllerJoints.size(); ++i)
            if (kControllerJoints[i] == name) return i;
        throw std::runtime_error("unknown joint " + name);
    }

    // Planner-ordered message: the stand pose plus offset * (1 + planner index) on every joint.
    sensor_msgs::msg::JointState targets(double offset)
    {
        sensor_msgs::msg::JointState msg;
        msg.name = kPlannerJoints;
        for (size_t k = 0; k < kPlannerJoints.size(); ++k)
            msg.position.push_back(kStand[k % 3] + offset * static_cast<double>(k + 1));
        return msg;
    }

    MppiStateConfig testConfig()
    {
        MppiStateConfig config;
        config.topic = "/state_mppi_test/joint_targets";
        config.command_timeout = 0.05;
        config.first_command_timeout = 0.2;
        config.entry_ramp_time = 0.1;
        // Go2 limits in controller order (FL, FR front; RL, RR rear thigh range).
        for (size_t i = 0; i < 12; ++i)
        {
            const bool rear = i >= 6;
            const std::array<double, 3> lower = {-1.0472, rear ? -0.5236 : -1.5708, -2.7227};
            const std::array<double, 3> upper = {1.0472, rear ? 4.5379 : 3.4907, -0.83776};
            config.joint_lower.push_back(lower[i % 3]);
            config.joint_upper.push_back(upper[i % 3]);
        }
        return config;
    }

    void runFor(StateMPPI& state, std::chrono::milliseconds duration,
                const sensor_msgs::msg::JointState* keep_sending = nullptr)
    {
        const auto end = std::chrono::steady_clock::now() + duration;
        while (std::chrono::steady_clock::now() < end)
        {
            if (keep_sending) check(state.acceptTargets(*keep_sending), "targets rejected while running");
            state.run(rclcpp::Time(), rclcpp::Duration(0, 2000000));
            if (state.fault()) return;
            std::this_thread::sleep_for(2ms);
        }
    }
}

int main(int argc, char** argv)
{
    setenv("ROS_DOMAIN_ID", "175", 1);
    setenv("ROS_LOCALHOST_ONLY", "1", 1);
    rclcpp::init(argc, argv);
    int result = 0;
    try
    {
        Rig rig;
        StateMPPI state(rig.interfaces, kControllerJoints, testConfig());
        const auto mppi = FSMStateName::MPPI;

        // Entry holds the measured pose with the configured gains and consumes the entry command.
        rig.interfaces.control_inputs_.command = 5;
        state.enter();
        check(rig.interfaces.control_inputs_.command == 0, "entry command not consumed");
        for (size_t i = 0; i < Rig::n; ++i)
        {
            near(rig.q(i), rig.position[i], "hold pose");
            near(rig.kp(i), 80.0, "kp");
            near(rig.kd(i), 3.5, "kd");
        }
        runFor(state, 50ms);
        check(state.checkChange() == mppi && !state.started(), "left MPPI before the first target");

        // Validation: lengths, missing joints, non-finite values.
        std::string error;
        auto bad = targets(0.0);
        bad.position.pop_back();
        check(!state.acceptTargets(bad, &error), "accepted mismatched lengths");
        bad = targets(0.0);
        bad.name.pop_back();
        bad.position.pop_back();
        check(!state.acceptTargets(bad, &error), "accepted a missing joint");
        bad = targets(0.0);
        bad.position[4] = std::nan("");
        check(!state.acceptTargets(bad, &error), "accepted NaN");

        // Name mapping and ramp: planner joint k lands on its controller index after the ramp.
        const auto good = targets(0.01);
        std::array<double, Rig::n> expected{};
        for (size_t k = 0; k < kPlannerJoints.size(); ++k)
            expected[controllerIndex(kPlannerJoints[k])] = good.position[k];
        runFor(state, 20ms, &good);
        check(state.started() && !state.fault(), "first target not started");
        for (size_t i = 0; i < Rig::n; ++i)
        {
            const double low = std::min(rig.position[i], expected[i]);
            const double high = std::max(rig.position[i], expected[i]);
            check(rig.q(i) > low + 1e-6 && rig.q(i) < high - 1e-6,
                  "no blend between the latched pose and the target on " + kControllerJoints[i]);
        }
        runFor(state, 150ms, &good);
        for (size_t i = 0; i < Rig::n; ++i) near(rig.q(i), expected[i], "mapped target " + kControllerJoints[i]);
        check(state.checkChange() == mppi, "left MPPI while targets are fresh");

        // A target clamped to a limit far from the last target is a jump: 1.07 rad on the FR knee.
        auto clamped = targets(0.01);
        clamped.position[2] = -0.5; // FR calf (planner index 2), above the knee bound -0.83776
        check(state.acceptTargets(clamped), "clamped target rejected");
        state.run(rclcpp::Time(), rclcpp::Duration(0, 2000000));
        check(state.checkChange() == FSMStateName::PASSIVE, "jump to the clamped knee target did not go passive");

        // Clamping without a jump: enter from a knee pose near the bound.
        auto near_limit = targets(0.0);
        near_limit.position[2] = -0.70; // beyond the knee bound, 0.06 rad from the measured -0.9
        rig.position[controllerIndex("FR_calf_joint")] = -0.9;
        state.enter();
        runFor(state, 150ms, &near_limit);
        near(rig.q(controllerIndex("FR_calf_joint")), -0.83776, "knee target not clamped", 1e-9);
        rig.position[controllerIndex("FR_calf_joint")] = kStand[2];

        // Stale targets -> passive with damping only.
        state.enter();
        runFor(state, 30ms, &good);
        check(state.started(), "restart failed");
        std::this_thread::sleep_for(80ms);
        state.run(rclcpp::Time(), rclcpp::Duration(0, 2000000));
        check(state.checkChange() == FSMStateName::PASSIVE, "stale targets did not go passive");
        for (size_t i = 0; i < Rig::n; ++i)
        {
            near(rig.kp(i), 0.0, "passive kp");
            near(rig.kd(i), 3.5, "passive kd");
        }

        // A target sent before entry is ignored; no target in time -> fixed stand.
        check(state.acceptTargets(good), "pre-entry target rejected");
        state.enter();
        runFor(state, 100ms);
        check(!state.started(), "pre-entry target was used");
        runFor(state, 200ms);
        check(state.checkChange() == FSMStateName::FIXEDDOWN, "missing first target did not return to stand");

        // First target far from the measured pose -> fixed stand, holding the latched pose.
        state.enter();
        const auto far = targets(0.06); // 0.72 rad on the last planner joint
        runFor(state, 20ms, &far);
        check(state.checkChange() == FSMStateName::FIXEDDOWN, "far first target accepted");
        for (size_t i = 0; i < Rig::n; ++i) near(rig.q(i), rig.position[i], "hold after far target");

        // Target jump while running -> passive.
        state.enter();
        runFor(state, 30ms, &good);
        const auto jump = targets(0.06);
        check(state.acceptTargets(jump), "jump rejected by validation");
        state.run(rclcpp::Time(), rclcpp::Duration(0, 2000000));
        check(state.checkChange() == FSMStateName::PASSIVE, "target jump did not go passive");

        // Tilt above max_tilt (0.8 rad): 60 degree roll -> passive.
        state.enter();
        rig.imu[0] = std::cos(M_PI / 6.0);
        rig.imu[1] = std::sin(M_PI / 6.0);
        runFor(state, 10ms, &good);
        check(state.checkChange() == FSMStateName::PASSIVE, "tilt did not go passive");
        rig.imu[0] = 1.0;
        rig.imu[1] = 0.0;

        // Operator commands.
        state.enter();
        rig.interfaces.control_inputs_.command = 1;
        check(state.checkChange() == FSMStateName::PASSIVE, "command 1 is not passive");
        rig.interfaces.control_inputs_.command = 2;
        check(state.checkChange() == FSMStateName::FIXEDDOWN, "command 2 is not fixed stand");
        rig.interfaces.control_inputs_.command = 4;
        check(state.checkChange() == mppi, "command 4 left MPPI");

        // Topic path: a planner-ordered message published on the topic starts the state.
        auto node = std::make_shared<rclcpp::Node>("state_mppi_test");
        state.createSubscription(node);
        auto publisher = node->create_publisher<sensor_msgs::msg::JointState>(testConfig().topic, 1);
        state.enter();
        const auto deadline = std::chrono::steady_clock::now() + 5s;
        while (!state.started() && std::chrono::steady_clock::now() < deadline)
        {
            publisher->publish(good);
            rclcpp::spin_some(node);
            state.run(rclcpp::Time(), rclcpp::Duration(0, 2000000));
            std::this_thread::sleep_for(5ms);
        }
        check(state.started() && !state.fault(), "no target arrived over the topic");

        std::cout << "state_mppi_test passed" << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr << "state_mppi_test failed: " << e.what() << std::endl;
        result = 1;
    }
    rclcpp::shutdown();
    return result;
}
