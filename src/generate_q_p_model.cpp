// src/generate_q_p_model.cpp
#include <rclcpp/rclcpp.hpp>
#include <random>
#include <fstream>
#include <string>
#include <vector>

#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>

using namespace std::chrono_literals;

class QPModelGenerator : public rclcpp::Node
{
public:
  QPModelGenerator()
  : Node("qp_model_generator")
  {
    // declare params
    this->declare_parameter<int>("n_samples", 80);
    this->declare_parameter<std::string>("output_csv", "/home/hieuthns/ros2_ws/src/ur_sim/Data/ur5_model_dataset.csv");
    this->declare_parameter<std::string>("robot_description_param", "robot_description");
    this->declare_parameter<std::string>("group", "ur5_manipulator");
    this->declare_parameter<std::string>("eef_link", "tool0");
  }

  void init()
  {
    N_ = this->get_parameter("n_samples").as_int();
    out_csv_ = this->get_parameter("output_csv").as_string();
    robot_desc_param_ = this->get_parameter("robot_description_param").as_string();
    group_name_ = this->get_parameter("group").as_string();
    eef_link_ = this->get_parameter("eef_link").as_string();

    RCLCPP_INFO(get_logger(), "QPModelGenerator: N=%d out=%s",
                N_, out_csv_.c_str());

    robot_model_loader::RobotModelLoader loader(this->shared_from_this(), robot_desc_param_);
    robot_model_ = loader.getModel();
    if (!robot_model_) {
      RCLCPP_ERROR(get_logger(), "Failed to load robot model from param '%s'.", robot_desc_param_.c_str());
      return;
    }

    joint_group_ = robot_model_->getJointModelGroup(group_name_);
    if (!joint_group_) {
      RCLCPP_ERROR(get_logger(), "JointModelGroup '%s' not found in robot model.", group_name_.c_str());
      return;
    }

    joint_names_ = joint_group_->getActiveJointModelNames();
    RCLCPP_INFO(get_logger(), "Joint count: %zu", joint_names_.size());

    robot_state_ = std::make_shared<moveit::core::RobotState>(robot_model_);
    robot_state_->setToDefaultValues();

    prepare_bounds();
    rng_.seed(std::random_device{}());

    generate_and_save();
  }

private:
  int N_;
  std::string out_csv_, robot_desc_param_, group_name_, eef_link_;
  moveit::core::RobotModelPtr robot_model_;
  const moveit::core::JointModelGroup *joint_group_{nullptr};
  std::shared_ptr<moveit::core::RobotState> robot_state_;
  std::vector<std::string> joint_names_;
  std::vector<std::pair<double,double>> bounds_;
  std::mt19937 rng_;

  void prepare_bounds()
  {
    bounds_.clear();
    for (const auto &v : joint_names_) {
      const moveit::core::VariableBounds &b = robot_model_->getVariableBounds(v);
      double lo = b.min_position_;
      double hi = b.max_position_;
      if (hi <= lo) { lo = -M_PI; hi = M_PI; }
      bounds_.push_back({lo, hi});
    }
  }

  std::vector<double> sample_q()
  {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::vector<double> q;
    q.reserve(bounds_.size());
    for (auto &b : bounds_) {
      double v = b.first + u(rng_) * (b.second - b.first);
      q.push_back(v);
    }
    return q;
  }

  void generate_and_save()
  {
    std::ofstream ofs(out_csv_);
    if (!ofs.is_open()) {
      RCLCPP_ERROR(get_logger(), "Cannot open output file: %s", out_csv_.c_str());
      return;
    }

    // HEADER
    for (size_t i=0;i<joint_names_.size();++i) {
      ofs << joint_names_[i] << ",";
    }
    ofs << "px,py,pz,"
        << "qx,qy,qz,qw\n";

    // DATA
    for (int i=0;i<N_;++i) {
      auto q = sample_q();

      robot_state_->setVariablePositions(joint_names_, q);
      robot_state_->update();

      Eigen::Isometry3d tf = robot_state_->getGlobalLinkTransform(eef_link_);
      Eigen::Vector3d p = tf.translation();
      Eigen::Quaterniond quat(tf.rotation());

      for (size_t j=0;j<q.size();++j) {
        ofs << q[j] << ",";
      }

      ofs << p.x() << "," << p.y() << "," << p.z() << ",";
      ofs << quat.x() << "," << quat.y() << "," << quat.z() << "," << quat.w() << "\n";

      RCLCPP_INFO(get_logger(), "sample %d: pos = [%.4f %.4f %.4f]", 
          i+1, p.x(), p.y(), p.z());
    }

    ofs.close();
    RCLCPP_INFO(get_logger(), "Saved dataset to %s", out_csv_.c_str());
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<QPModelGenerator>();
  node->init();
  rclcpp::shutdown();
  return 0;
}
