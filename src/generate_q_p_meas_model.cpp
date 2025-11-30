// src/generate_q_p_meas.cpp
#include <rclcpp/rclcpp.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>

class QPMeasGenerator : public rclcpp::Node
{
public:
    QPMeasGenerator() : Node("qp_meas_generator")
    {
        this->declare_parameter<std::string>("input_csv", "/home/hieuthns/ros2_ws/src/ur_sim/Data/ur5_model_dataset.csv");
        this->declare_parameter<std::string>("output_csv", "/home/hieuthns/ros2_ws/src/ur_sim/Data/ur5_meas_dataset.csv");
        this->declare_parameter<std::string>("robot_description_param", "robot_description");
        this->declare_parameter<std::string>("group", "ur5_manipulator");
        this->declare_parameter<std::string>("eef_link", "tool0");
    }

    void init()
    {
        // Load parameters
        input_csv_  = this->get_parameter("input_csv").as_string();
        output_csv_ = this->get_parameter("output_csv").as_string();
        robot_desc_param_ = this->get_parameter("robot_description_param").as_string();
        group_name_ = this->get_parameter("group").as_string();
        eef_link_   = this->get_parameter("eef_link").as_string();

        RCLCPP_INFO(get_logger(), "Input CSV : %s", input_csv_.c_str());
        RCLCPP_INFO(get_logger(), "Output CSV: %s", output_csv_.c_str());

        // Load robot model (MUST use shared_from_this here, not in constructor)
        robot_model_loader::RobotModelLoader loader(shared_from_this(), robot_desc_param_);
        robot_model_ = loader.getModel();

        if (!robot_model_) {
            RCLCPP_ERROR(get_logger(), "Failed to load robot model from param '%s'.",
                         robot_desc_param_.c_str());
            return;
        }

        joint_group_ = robot_model_->getJointModelGroup(group_name_);
        if (!joint_group_) {
            RCLCPP_ERROR(get_logger(), "Joint group '%s' not found.", group_name_.c_str());
            return;
        }

        joint_names_ = joint_group_->getActiveJointModelNames();
        robot_state_ = std::make_shared<moveit::core::RobotState>(robot_model_);
        robot_state_->setToDefaultValues();

        process_csv();
    }

private:
    std::string input_csv_, output_csv_, robot_desc_param_, group_name_, eef_link_;
    moveit::core::RobotModelPtr robot_model_;
    const moveit::core::JointModelGroup *joint_group_;
    moveit::core::RobotStatePtr robot_state_;
    std::vector<std::string> joint_names_;

    void process_csv()
    {
        std::ifstream ifs(input_csv_);
        if (!ifs.is_open()) {
            RCLCPP_ERROR(get_logger(), "Cannot open input CSV: %s", input_csv_.c_str());
            return;
        }

        std::ofstream ofs(output_csv_);
        if (!ofs.is_open()) {
            RCLCPP_ERROR(get_logger(), "Cannot open output CSV: %s", output_csv_.c_str());
            return;
        }

        // Write header including quaternion
        ofs << "q1,q2,q3,q4,q5,q6,px,py,pz,qx,qy,qz,qw\n";

        std::string line;
        // Peek first line to detect header (if present)
        if (!std::getline(ifs, line)) {
            RCLCPP_ERROR(get_logger(), "Input CSV is empty: %s", input_csv_.c_str());
            return;
        }
        bool first_is_header = false;
        {
            // if contains non-numeric characters (letters) treat as header
            for (char c : line) {
                if (std::isalpha(static_cast<unsigned char>(c))) { first_is_header = true; break; }
            }
        }
        if (!first_is_header) {
            // first line is data -> process it
            process_line_and_write(line, ofs);
        }

        // process remaining lines
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            process_line_and_write(line, ofs);
        }

        ofs.close();
        RCLCPP_INFO(get_logger(), "Saved MEAS dataset to %s", output_csv_.c_str());
    }

    void process_line_and_write(const std::string &line, std::ofstream &ofs)
    {
        std::stringstream ss(line);
        std::string cell;
        std::vector<double> q;

        // read up to 6 joint values (robust to input having extra columns)
        for (int i = 0; i < 6; ++i) {
            if (!std::getline(ss, cell, ',')) {
                RCLCPP_WARN(get_logger(), "Line has fewer than 6 joint values, skipping: %s", line.c_str());
                return;
            }
            try {
                q.push_back(std::stod(cell));
            } catch (...) {
                RCLCPP_WARN(get_logger(), "Bad joint value in line, skipping: %s", line.c_str());
                return;
            }
        }

        // Set joint values to robot state
        robot_state_->setVariablePositions(joint_names_, q);
        robot_state_->update();

        // get FK transform
        Eigen::Isometry3d T = robot_state_->getGlobalLinkTransform(eef_link_);
        double px = T.translation().x();
        double py = T.translation().y();
        double pz = T.translation().z();

        Eigen::Quaterniond quat(T.rotation()); // x,y,z,w

        // write to CSV: q1..q6, px,py,pz, qx,qy,qz,qw
        ofs << q[0] << "," << q[1] << "," << q[2] << ","
            << q[3] << "," << q[4] << "," << q[5] << ","
            << std::setprecision(9) << px << "," << py << "," << pz << ","
            << quat.x() << "," << quat.y() << "," << quat.z() << "," << quat.w() << "\n";
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<QPMeasGenerator>();
    node->init();   // <-- MUST CALL AFTER CONSTRUCTION

    // only spin some for logging
    rclcpp::spin_some(node);
    rclcpp::shutdown();
    return 0;
}
