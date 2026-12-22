//
// MPPI FSM state, see the header for the protocol and the faults.
//

#include "ocs2_quadruped_controller/FSM/StateMPPI.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ocs2::legged_robot
{
    namespace
    {
        bool exceeds(const std::chrono::steady_clock::duration elapsed, const double seconds)
        {
            return elapsed > std::chrono::duration<double>(seconds);
        }
    }

    StateMPPI::StateMPPI(CtrlInterfaces& ctrl_interfaces, std::vector<std::string> joint_names,
                         MppiStateConfig config)
        : FSMState(FSMStateName::MPPI, "mppi", ctrl_interfaces),
          joint_names_(std::move(joint_names)),
          config_(std::move(config))
    {
        const size_t n = joint_names_.size();
        if ((!config_.joint_lower.empty() && config_.joint_lower.size() != n) ||
            config_.joint_lower.size() != config_.joint_upper.size())
        {
            throw std::invalid_argument("mppi.joint_lower/joint_upper must be empty or have one value per joint");
        }
        for (size_t i = 0; i < n; ++i) joint_index_.emplace(joint_names_[i], i);
        latched_.assign(n, 0.0);
        target_.assign(n, 0.0);
        command_.assign(n, 0.0);
        Targets empty;
        empty.position.assign(n, std::numeric_limits<double>::quiet_NaN());
        buffer_.initRT(empty);
    }

    bool StateMPPI::acceptTargets(const sensor_msgs::msg::JointState& msg, std::string* error)
    {
        const auto reject = [error](std::string reason)
        {
            if (error) *error = std::move(reason);
            return false;
        };
        if (msg.position.size() != msg.name.size())
            return reject("position and name have different lengths");

        Targets targets;
        targets.position.assign(joint_names_.size(), std::numeric_limits<double>::quiet_NaN());
        size_t found = 0;
        for (size_t k = 0; k < msg.name.size(); ++k)
        {
            const auto it = joint_index_.find(msg.name[k]);
            if (it == joint_index_.end()) continue; // Joints this controller does not command.
            const double value = msg.position[k];
            if (!std::isfinite(value)) return reject("non-finite target for " + msg.name[k]);
            const size_t i = it->second;
            if (std::isnan(targets.position[i])) ++found;
            targets.position[i] = config_.joint_lower.empty()
                                      ? value
                                      : std::clamp(value, config_.joint_lower[i], config_.joint_upper[i]);
        }
        if (found != joint_names_.size()) return reject("targets do not name every controller joint");

        targets.stamp = Clock::now();
        targets.sequence = received_.fetch_add(1) + 1;
        buffer_.writeFromNonRT(targets);
        return true;
    }

    void StateMPPI::onTargets(const sensor_msgs::msg::JointState& msg)
    {
        std::string error;
        if (acceptTargets(msg, &error)) return;
        const auto count = rejected_.fetch_add(1) + 1;
        if (count == 1 || count % 100 == 0)
        {
            RCLCPP_WARN(logger_, "MPPI: rejected target message (%lu so far): %s",
                        static_cast<unsigned long>(count), error.c_str());
        }
    }

    double StateMPPI::measuredPosition(const size_t i) const
    {
        return ctrl_interfaces_.joint_position_state_interface_[i].get().get_value();
    }

    double StateMPPI::tiltAngle() const
    {
        // imu_interfaces start with orientation.w, x, y, z (robot_control.yaml).
        const auto& imu = ctrl_interfaces_.imu_state_interface_;
        if (imu.size() < 4) return 0.0;
        const double w = imu[0].get().get_value();
        const double x = imu[1].get().get_value();
        const double y = imu[2].get().get_value();
        const double z = imu[3].get().get_value();
        const double norm2 = w * w + x * x + y * y + z * z;
        if (!(norm2 > 1e-6)) return 0.0;
        // Base z axis expressed in the world frame, z component: 1 - 2 (x^2 + y^2) for a unit quaternion.
        const double cos_tilt = 1.0 - 2.0 * (x * x + y * y) / norm2;
        return std::acos(std::clamp(cos_tilt, -1.0, 1.0));
    }

    void StateMPPI::writeHold(const std::vector<double>& position)
    {
        for (size_t i = 0; i < joint_names_.size(); ++i)
        {
            ctrl_interfaces_.joint_torque_command_interface_[i].get().set_value(0.0);
            ctrl_interfaces_.joint_position_command_interface_[i].get().set_value(position[i]);
            ctrl_interfaces_.joint_velocity_command_interface_[i].get().set_value(0.0);
            ctrl_interfaces_.joint_kp_command_interface_[i].get().set_value(config_.kp);
            ctrl_interfaces_.joint_kd_command_interface_[i].get().set_value(config_.kd);
        }
    }

    void StateMPPI::writeDamping()
    {
        for (size_t i = 0; i < joint_names_.size(); ++i)
        {
            ctrl_interfaces_.joint_torque_command_interface_[i].get().set_value(0.0);
            ctrl_interfaces_.joint_position_command_interface_[i].get().set_value(measuredPosition(i));
            ctrl_interfaces_.joint_velocity_command_interface_[i].get().set_value(0.0);
            ctrl_interfaces_.joint_kp_command_interface_[i].get().set_value(0.0);
            ctrl_interfaces_.joint_kd_command_interface_[i].get().set_value(config_.passive_kd);
        }
    }

    void StateMPPI::fail(const char* reason, const FSMStateName next)
    {
        fault_ = reason;
        fault_next_ = next;
        if (next == FSMStateName::PASSIVE) writeDamping();
        else writeHold(latched_);
        RCLCPP_WARN(logger_, "MPPI: %s -> %s", reason, next == FSMStateName::PASSIVE ? "passive" : "fixed stand");
    }

    void StateMPPI::enter()
    {
        for (size_t i = 0; i < joint_names_.size(); ++i) latched_[i] = measuredPosition(i);
        target_ = latched_;
        command_ = latched_;
        entry_time_ = Clock::now();
        entry_sequence_ = received_.load();
        last_sequence_ = entry_sequence_;
        started_ = false;
        fault_ = nullptr;
        fault_next_ = FSMStateName::PASSIVE;
        // Consume the entry command so that a held key does not act again in the next state.
        ctrl_interfaces_.control_inputs_.command = 0;
        writeHold(latched_);
        RCLCPP_INFO(logger_, "MPPI: holding the stand pose, waiting for targets on %s", config_.topic.c_str());
    }

    void StateMPPI::run(const rclcpp::Time& /*time*/, const rclcpp::Duration& /*period*/)
    {
        if (fault_) return; // fail() already wrote the fault command; checkChange() leaves the state.
        if (tiltAngle() > config_.max_tilt)
        {
            fail("base tilt above mppi.max_tilt", FSMStateName::PASSIVE);
            return;
        }

        const auto now = Clock::now();
        const Targets* targets = buffer_.readFromRT();
        if (targets && targets->sequence > last_sequence_ && targets->sequence > entry_sequence_)
        {
            for (size_t i = 0; i < joint_names_.size(); ++i)
            {
                if (!started_ && std::abs(targets->position[i] - measuredPosition(i)) > config_.max_entry_error)
                {
                    fail("first target too far from the measured pose (mppi.max_entry_error)",
                         FSMStateName::FIXEDDOWN);
                    return;
                }
                if (started_ && std::abs(targets->position[i] - target_[i]) > config_.max_target_step)
                {
                    fail("target jump above mppi.max_target_step", FSMStateName::PASSIVE);
                    return;
                }
            }
            if (!started_)
            {
                started_ = true;
                ramp_start_ = now;
                RCLCPP_INFO(logger_, "MPPI: first target received, ramping in over %.2f s",
                            config_.entry_ramp_time);
            }
            std::copy(targets->position.begin(), targets->position.end(), target_.begin());
            last_sequence_ = targets->sequence;
            last_target_stamp_ = targets->stamp;
        }

        if (!started_)
        {
            if (exceeds(now - entry_time_, config_.first_command_timeout))
            {
                fail("no target within mppi.first_command_timeout", FSMStateName::FIXEDDOWN);
                return;
            }
            writeHold(latched_);
            return;
        }
        if (exceeds(now - last_target_stamp_, config_.command_timeout))
        {
            fail("targets stale (mppi.command_timeout)", FSMStateName::PASSIVE);
            return;
        }

        double alpha = 1.0;
        if (config_.entry_ramp_time > 0.0)
        {
            alpha = std::min(1.0, std::chrono::duration<double>(now - ramp_start_).count() / config_.entry_ramp_time);
        }
        for (size_t i = 0; i < joint_names_.size(); ++i)
        {
            command_[i] = latched_[i] + alpha * (target_[i] - latched_[i]);
        }
        writeHold(command_);
    }

    void StateMPPI::exit()
    {
    }

    FSMStateName StateMPPI::checkChange()
    {
        if (fault_) return fault_next_;
        switch (ctrl_interfaces_.control_inputs_.command)
        {
        case 1:
            return FSMStateName::PASSIVE;
        case 2:
            return FSMStateName::FIXEDDOWN; // back to fixed stand
        default:
            return FSMStateName::MPPI;
        }
    }
}
