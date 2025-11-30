// generate_q_p_meas_model.cpp
#include <rclcpp/rclcpp.hpp>
#include <random>
#include <fstream>
#include <string>
#include <vector>

#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>

using namespace std::chrono_literals;

class QPMGenerator : public rclcpp::Node
{
public:
  QPMGenerator() : Node("q_p_meas_model_generator")
  {
    this->declare_parameter<int>("n_samples", 80);
    this->declare_parameter<std::string>("output_csv", "/tmp/ur5_q_p_dataset.csv");
    this->declare_parameter<std::string>("meas_param", "robot_description");
    this->declare_parameter<std::string>("model_param", "robot_description_model");
    this->declare_parameter<std::string>("group", "ur_manipulator");
    this->declare_parameter<std::string>("eef_link", "tool0");
    this->declare_parameter<double>("meas_noise_mm", 0.0); // gaussian noise std (mm)

    N_ = this->get_parameter("n_samples").as_int();
    out_csv_ = this->get_parameter("output_csv").as_string();
    meas_param_ = this->get_parameter("meas_param").as_string();
    model_param_ = this->get_parameter("model_param").as_string();
    group_name_ = this->get_parameter("group").as_string();
    eef_link_ = this->get_parameter("eef_link").as_string();
    meas_noise_mm_ = this->get_parameter("meas_noise_mm").as_double();

    RCLCPP_INFO(get_logger(), "N=%d, out=%s, meas_param=%s, model_param=%s, group=%s, eef=%s, noise(mm)=%.3f",
                N_, out_csv_.c_str(), meas_param_.c_str(), model_param_.c_str(), group_name_.c_str(), eef_link_.c_str(), meas_noise_mm_);

    // Load two robot models from two different parameter names
    robot_model_loader::RobotModelLoader meas_loader(this->get_node_base_interface(), meas_param_);
    robot_model_loader::RobotModelLoader model_loader(this->get_node_base_interface(), model_param_);

    meas_model_ = meas_loader.getModel();
    model_model_ = model_loader.getModel();

    if (!meas_model_ || !model_model_) {
      RCLCPP_ERROR(get_logger(), "Failed to load one or both robot models. Make sure both params are on parameter server.");
      rclcpp::shutdown();
      return;
    }

    // both should share same joint group name
    meas_group_ = meas_model_->getJointModelGroup(group_name_);
    model_group_ = model_model_->getJointModelGroup(group_name_);
    if (!meas_group_ || !model_group_) {
      RCLCPP_ERROR(get_logger(), "JointModelGroup '%s' not found in one of models.", group_name_.c_str());
      rclcpp::shutdown();
      return;
    }

    // retrieve joint variable names (active joints)
    joint_names_ = meas_group_->getActiveJointModelNames();
    // sanity: also ensure model_group_ has same variable names (order)
    auto model_joint_names = model_group_->getActiveJointModelNames();
    if (model_joint_names != joint_names_) {
      RCLCPP_WARN(get_logger(), "Joint name ordering between meas and model differs! Ensure same order.");
    }

    meas_state_ = std::make_shared<moveit::core::RobotState>(meas_model_);
    model_state_ = std::make_shared<moveit::core::RobotState>(model_model_);
    meas_state_->setToDefaultValues();
    model_state_->setToDefaultValues();

    // prepare joint bounds
    prepare_bounds();

    // rng
    rng_.seed(std::random_device{}());
    noise_gen_ = std::normal_distribution<double>(0.0, meas_noise_mm_/1000.0); // convert mm->m

    // generate and save
    generate_and_save();

    rclcpp::shutdown();
  }

private:
  int N_;
  std::string out_csv_, meas_param_, model_param_, group_name_, eef_link_;
  double meas_noise_mm_;

  moveit::core::RobotModelPtr meas_model_, model_model_;
  const moveit::core::JointModelGroup* meas_group_;
  const moveit::core::JointModelGroup* model_group_;
  std::shared_ptr<moveit::core::RobotState> meas_state_, model_state_;
  std::vector<std::string> joint_names_;
  std::vector<std::pair<double,double>> bounds_;

  std::mt19937 rng_;
  std::normal_distribution<double> noise_gen_;

  void prepare_bounds()
  {
    bounds_.clear();
    for (const auto &vname : joint_names_) {
      const moveit::core::VariableBounds &b = meas_model_->getVariableBounds()[vname];
      double lo = b.min_position_;
      double hi = b.max_position_;
      if (hi <= lo) { lo = -M_PI; hi = M_PI; }
      bounds_.push_back({lo, hi});
      RCLCPP_INFO(get_logger(), "Joint %s bounds [%.3f, %.3f]", vname.c_str(), lo, hi);
    }
  }

  std::vector<double> sample_q()
  {
    std::vector<double> q;
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (auto &b : bounds_) {
      double v = b.first + dist(rng_) * (b.second - b.first);
      q.push_back(v);
    }
    return q;
  }

  void generate_and_save()
  {
    std::ofstream ofs(out_csv_);
    if (!ofs.is_open()) {
      RCLCPP_ERROR(get_logger(), "Cannot open output file %s", out_csv_.c_str());
      return;
    }

    // header
    for (size_t i=0;i<joint_names_.size();++i) {
      ofs << joint_names_[i] << ",";
    }
    ofs << "px_meas,py_meas,pz_meas,px_model,py_model,pz_model\n";

    for (int i=0;i<N_;++i) {
      auto q = sample_q();

      // set to both states (must match variable ordering)
      meas_state_->setVariablePositions(joint_names_, q);
      meas_state_->update();
      model_state_->setVariablePositions(joint_names_, q);
      model_state_->update();

      // FK
      Eigen::Isometry3d tf_meas = meas_state_->getGlobalLinkTransform(eef_link_);
      Eigen::Isometry3d tf_model = model_state_->getGlobalLinkTransform(eef_link_);

      double px_meas = tf_meas.translation().x();
      double py_meas = tf_meas.translation().y();
      double pz_meas = tf_meas.translation().z();
      // add sensor noise if requested
      if (meas_noise_mm_ > 0.0) {
        px_meas += noise_gen_(rng_);
        py_meas += noise_gen_(rng_);
        pz_meas += noise_gen_(rng_);
      }

      double px_model = tf_model.translation().x();
      double py_model = tf_model.translation().y();
      double pz_model = tf_model.translation().z();

      // write row
      for (size_t j=0;j<q.size();++j) {
        ofs << q[j] << ",";
      }
      ofs << px_meas << "," << py_meas << "," << pz_meas << ",";
      ofs << px_model << "," << py_model << "," << pz_model << "\n";

      RCLCPP_INFO(get_logger(), "Saved sample %d: meas(%.3f %.3f %.3f) model(%.3f %.3f %.3f)", i+1,
                  px_meas, py_meas, pz_meas, px_model, py_model, pz_model);
    }

    ofs.close();
    RCLCPP_INFO(get_logger(), "Dataset saved to %s", out_csv_.c_str());
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<QPMGenerator>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
