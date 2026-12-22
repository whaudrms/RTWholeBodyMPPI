//
// MPPI FSM state: forwards joint position targets from an external planner
// (RTWholeBodyMPPI scripts/run_mppi_locomotion_ros2.py) to the joint PD of the hardware.
//
// Entry from fixed stand (command mppi.entry_command). The latched pose is held until the
// first target arrives, then blended in over mppi.entry_ramp_time. Faults:
//   no first target within first_command_timeout, first target too far from the pose -> fixed stand
//   targets older than command_timeout, a target jump, base tilt above max_tilt        -> passive
// Command 1 is passive and command 2 returns to fixed stand, as in the other states.
//

#ifndef STATEMPPI_H
#define STATEMPPI_H

#include <controller_common/FSM/FSMState.h>
#include <rclcpp/rclcpp.hpp>
#include <realtime_tools/realtime_buffer.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ocs2::legged_robot
{
    struct MppiStateConfig
    {
        std::string topic = "/mppi/joint_targets";
        // Joint PD for every target; must equal the actuator gains of the MPPI rollout model.
        double kp = 80.0;
        double kd = 3.5;
        double passive_kd = 3.5;              // damping written on a fault (StatePassive uses the same)
        double command_timeout = 0.1;         // [s] newest target older than this while running -> passive
        double first_command_timeout = 2.0;   // [s] after entry without a first target -> fixed stand
        double entry_ramp_time = 0.3;         // [s] blend from the latched pose to the planner targets
        double max_entry_error = 0.5;         // [rad] first target vs measured position, any joint
        double max_target_step = 0.5;         // [rad] between consecutive targets, any joint
        double max_tilt = 0.8;                // [rad] angle between base z and world z
        // Joint limits in controller joint order for clamping targets; empty disables clamping.
        std::vector<double> joint_lower;
        std::vector<double> joint_upper;
    };

    class StateMPPI final : public FSMState
    {
    public:
        StateMPPI(CtrlInterfaces& ctrl_interfaces, std::vector<std::string> joint_names, MppiStateConfig config);

        // Non-realtime: subscribe to the target topic (call from on_configure; rclcpp or lifecycle node).
        template <typename NodeT>
        void createSubscription(const std::shared_ptr<NodeT>& node)
        {
            logger_ = node->get_logger();
            subscription_ = node->template create_subscription<sensor_msgs::msg::JointState>(
                config_.topic, rclcpp::SensorDataQoS().keep_last(1),
                [this](const sensor_msgs::msg::JointState::SharedPtr msg) { onTargets(*msg); });
        }

        void enter() override;

        void run(const rclcpp::Time& time, const rclcpp::Duration& period) override;

        void exit() override;

        FSMStateName checkChange() override;

        // Non-realtime: validate a message (all controller joints, finite) and hand it to run().
        // Returns false with the reason when the message is rejected.
        bool acceptTargets(const sensor_msgs::msg::JointState& msg, std::string* error = nullptr);

        // Reason of the last fault (nullptr when none); valid until the next enter().
        [[nodiscard]] const char* fault() const { return fault_; }
        [[nodiscard]] bool started() const { return started_; }

    private:
        using Clock = std::chrono::steady_clock;

        struct Targets
        {
            std::vector<double> position; // controller joint order, clamped
            Clock::time_point stamp{};
            std::uint64_t sequence = 0;
        };

        void onTargets(const sensor_msgs::msg::JointState& msg);
        void writeHold(const std::vector<double>& position);
        void writeDamping();
        void fail(const char* reason, FSMStateName next);
        [[nodiscard]] double tiltAngle() const;
        [[nodiscard]] double measuredPosition(size_t i) const;

        std::vector<std::string> joint_names_;
        std::unordered_map<std::string, size_t> joint_index_;
        MppiStateConfig config_;
        rclcpp::Logger logger_ = rclcpp::get_logger("StateMPPI");
        rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr subscription_;

        realtime_tools::RealtimeBuffer<Targets> buffer_;
        std::atomic<std::uint64_t> received_{0};
        std::atomic<std::uint64_t> rejected_{0};

        // Realtime state, preallocated in the constructor.
        std::vector<double> latched_;
        std::vector<double> target_;
        std::vector<double> command_;
        Clock::time_point entry_time_{};
        Clock::time_point ramp_start_{};
        Clock::time_point last_target_stamp_{};
        std::uint64_t entry_sequence_ = 0;
        std::uint64_t last_sequence_ = 0;
        bool started_ = false;
        const char* fault_ = nullptr;
        FSMStateName fault_next_ = FSMStateName::PASSIVE;
    };
}

#endif //STATEMPPI_H
