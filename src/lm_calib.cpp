// src/lm_calib.cpp
#include <rclcpp/rclcpp.hpp>
// #include <robot_model_loader/robot_model_loader.h>
// #include <moveit/robot_state/robot_state.h>
#include <Eigen/Dense>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <iomanip>
#include <stdexcept>

#include <moveit/robot_model_loader/robot_model_loader.h>
#include <moveit/robot_state/robot_state.h>

struct Sample {
  std::vector<double> q; // 6
  Eigen::Vector3d p_meas;   // used for measured TCP or model TCP (depending on file)
  Eigen::Matrix3d R_meas;   // optional rotation (from quaternion in CSV)
};

static std::vector<Sample> load_csv(const std::string &path)
{
  std::vector<Sample> out;
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Cannot open CSV: " + path);
  }
  std::string line;
  // read header (if present)
  if (!std::getline(ifs, line)) return out;
  // if header doesn't contain letters it's probably data, but we keep it simple:
  // if header looks like numbers, parse it as first data row.
  bool header_is_data = false;
  {
    std::stringstream hh(line);
    std::string part;
    int cnt=0;
    while (std::getline(hh, part, ',') && cnt<6) { cnt++; }
    if (cnt < 6) header_is_data = true;
  }
  if (header_is_data) {
    // rewind to parse this line too
    ifs.clear();
    ifs.seekg(0);
  }

  while (std::getline(ifs, line)) {
    if (line.size() < 5) continue;
    std::stringstream ss(line);
    Sample s; s.q.assign(6,0.0);
    std::string tok;
    // parse q1..q6
    for (int i=0;i<6;i++){
      if (!std::getline(ss, tok, ',')) throw std::runtime_error("Bad CSV format (q) in " + path);
      s.q[i] = std::stod(tok);
    }
    // px,py,pz
    std::string px,py,pz;
    if (!std::getline(ss, px, ',')) throw std::runtime_error("Bad CSV format (px) in " + path);
    if (!std::getline(ss, py, ',')) throw std::runtime_error("Bad CSV format (py) in " + path);
    if (!std::getline(ss, pz, ',')) throw std::runtime_error("Bad CSV format (pz) in " + path);
    s.p_meas = Eigen::Vector3d(std::stod(px), std::stod(py), std::stod(pz));

    // try to read next 4 values as quaternion qx,qy,qz,qw (optional)
    std::string qx,qy,qz,qw;
    if (std::getline(ss, qx, ',')) {
      if (std::getline(ss, qy, ',') && std::getline(ss, qz, ',') && std::getline(ss, qw, ',')) {
        double dx = std::stod(qx), dy = std::stod(qy), dz = std::stod(qz), dw = std::stod(qw);
        Eigen::Quaterniond qq(dw, dx, dy, dz);
        s.R_meas = qq.toRotationMatrix();
      } else {
        s.R_meas = Eigen::Matrix3d::Identity();
      }
    } else {
      s.R_meas = Eigen::Matrix3d::Identity();
    }
    out.push_back(s);
  }
  return out;
}

static Eigen::Vector3d rotLog(const Eigen::Matrix3d &R)
{
  Eigen::AngleAxisd aa(R);
  double ang = aa.angle();
  Eigen::Vector3d ax = aa.axis();
  if (!std::isfinite(ang) || std::abs(ang) < 1e-12) return Eigen::Vector3d::Zero();
  return ax * ang;
}

class LMCalib : public rclcpp::Node {
public:
  LMCalib(): Node("lm_calib_node")
  {
    this->declare_parameter<std::string>("csv_model", "/tmp/ur5_model_dataset.csv");
    this->declare_parameter<std::string>("csv_meas",  "/tmp/ur5_meas_dataset.csv");
    this->declare_parameter<std::string>("eef_link", "tool0");
    this->declare_parameter<std::string>("group", "ur5_manipulator");
    this->declare_parameter<int>("max_iter", 40);
    this->declare_parameter<double>("w_rot", 1.0);
    this->declare_parameter<double>("fd_eps", 1e-6);
    this->declare_parameter<double>("lambda", 1e-3);
  }

  int run() {
    // read params
    csv_model_ = this->get_parameter("csv_model").as_string();
    csv_meas_  = this->get_parameter("csv_meas").as_string();
    eef_link_  = this->get_parameter("eef_link").as_string();
    group_name_ = this->get_parameter("group").as_string();
    int max_iter = this->get_parameter("max_iter").as_int();
    w_rot_ = this->get_parameter("w_rot").as_double();
    fd_eps_ = this->get_parameter("fd_eps").as_double();
    lambda_ = this->get_parameter("lambda").as_double();

    RCLCPP_INFO(get_logger(), "CSV model: %s", csv_model_.c_str());
    RCLCPP_INFO(get_logger(), "CSV meas : %s", csv_meas_.c_str());

    // load both CSVs
    std::vector<Sample> model_samples;
    std::vector<Sample> meas_samples;
    try {
      model_samples = load_csv(csv_model_);
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "Failed loading model CSV: %s", e.what());
      return 1;
    }
    try {
      meas_samples = load_csv(csv_meas_);
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "Failed loading meas CSV: %s", e.what());
      return 1;
    }

    if (model_samples.size() != meas_samples.size()) {
      RCLCPP_ERROR(get_logger(), "Model and Meas sample count mismatch (%zu vs %zu)", model_samples.size(), meas_samples.size());
      return 1;
    }
    samples_model_ = std::move(model_samples);
    samples_meas_  = std::move(meas_samples);
    N_ = static_cast<int>(samples_model_.size());
    if (N_ == 0) {
      RCLCPP_ERROR(get_logger(), "No samples loaded.");
      return 1;
    }
    RCLCPP_INFO(get_logger(), "Loaded %d samples", N_);

    // create loader node to avoid shared_from_this ambiguity
    auto loader_node = std::make_shared<rclcpp::Node>("lm_calib_loader_node");
    robot_model_loader::RobotModelLoader loader(loader_node, "robot_description");
    robot_model_ = loader.getModel();
    if (!robot_model_) {
      RCLCPP_ERROR(get_logger(), "Failed loading robot model (robot_description param). Ensure robot_description is available.");
      return 1;
    }
    joint_group_ = robot_model_->getJointModelGroup(group_name_);
    if (!joint_group_) {
      RCLCPP_ERROR(get_logger(), "JointModelGroup '%s' not found in model.", group_name_.c_str());
      return 1;
    }

    robot_state_ = std::make_shared<moveit::core::RobotState>(robot_model_);
    robot_state_->setToDefaultValues();
    robot_state_work_ = std::make_unique<moveit::core::RobotState>(robot_model_);

    // parameters: tx,ty,tz + 6 joint biases
    p_.resize(9);
    p_.setZero();
    RCLCPP_INFO(get_logger(), "Starting LM optimize with %d params (tool tx,ty,tz + 6 joint biases).", (int)p_.size());

    // LM main loop
    for (int iter=0; iter<max_iter; ++iter) {
      int m = N_ * 6;
      Eigen::VectorXd evec = Eigen::VectorXd::Zero(m);
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(m, p_.size());
      double cost = 0.0;

      for (int k=0;k<N_;++k) {
        // q from model file, add biases
        std::vector<double> q6 = samples_model_[k].q;
        for (int j=0;j<6;++j) q6[j] += p_(3 + j);

        // compute FK (model)
        Eigen::Isometry3d Tm = compute_model_fk(q6, p_);
        Eigen::Vector3d pmod = Tm.translation();
        Eigen::Matrix3d Rmod = Tm.rotation();

        // measured pose comes from meas file
        Eigen::Vector3d pmeas = samples_meas_[k].p_meas;
        Eigen::Matrix3d Rmeas = samples_meas_[k].R_meas;

        Eigen::Vector3d dp = pmeas - pmod;
        Eigen::Matrix3d Rerr = Rmod.transpose() * Rmeas;
        Eigen::Vector3d drot = rotLog(Rerr);

        Eigen::Vector3d err_pos = dp;
        Eigen::Vector3d err_rot = drot * w_rot_;

        int base_idx = k*6;
        evec.segment<3>(base_idx) = err_pos;
        evec.segment<3>(base_idx+3) = err_rot;

        cost += err_pos.squaredNorm() + err_rot.squaredNorm();

        // finite difference per parameter
        for (int pj=0; pj<p_.size(); ++pj) {
          Eigen::VectorXd p_pert = p_;
          p_pert(pj) += fd_eps_;

          std::vector<double> q6p = samples_model_[k].q;
          for (int j=0;j<6;++j) q6p[j] += p_pert(3 + j);

          Eigen::Isometry3d Tpert = compute_model_fk(q6p, p_pert);
          Eigen::Vector3d pmod_p = Tpert.translation();
          Eigen::Matrix3d Rmod_p = Tpert.rotation();

          Eigen::Vector3d dp_p = samples_meas_[k].p_meas - pmod_p;
          Eigen::Matrix3d Rerr_p = Rmod_p.transpose() * samples_meas_[k].R_meas;
          Eigen::Vector3d drot_p = rotLog(Rerr_p);

          Eigen::Vector3d dpos = (dp_p - dp) / fd_eps_;
          Eigen::Vector3d drot_num = (drot_p - drot) / fd_eps_;
          J.block<3,1>(base_idx, pj) = dpos;
          J.block<3,1>(base_idx+3, pj) = drot_num * w_rot_;
        }
      } // end samples

      Eigen::MatrixXd A = J.transpose() * J;
      Eigen::VectorXd g = J.transpose() * evec;
      double gnorm = g.norm();
      RCLCPP_INFO(get_logger(), "[iter %d] cost=%.9f gnorm=%.6e lambda=%.3e", iter, cost, gnorm, lambda_);

      if (gnorm < 1e-9) break;

      Eigen::VectorXd diag = A.diagonal();
      Eigen::MatrixXd A_d = A;
      for (int i=0;i<A_d.rows();++i) A_d(i,i) += lambda_ * (diag(i) > 0 ? diag(i) : 1.0);

      Eigen::VectorXd dp = - A_d.ldlt().solve(g);
      Eigen::VectorXd p_new = p_ + dp;
      double cost_new = eval_cost(p_new);

      if (cost_new < cost) {
        p_ = p_new;
        lambda_ *= 0.7;
      } else {
        lambda_ *= 2.0;
      }

      if (dp.norm() < 1e-9) {
        RCLCPP_INFO(get_logger(), "Parameter increment tiny -> stop");
        break;
      }
    } // iter

    // final
    RCLCPP_INFO(get_logger(), "Final params:");
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(9);
    for (int i=0;i<p_.size();++i) oss << p_(i) << (i+1<p_.size()? ", ":"");
    RCLCPP_INFO(get_logger(), "%s", oss.str().c_str());

    std::string outp = "/tmp/lm_calib_params.txt";
    std::ofstream ofs(outp);
    for (int i=0;i<p_.size();++i) ofs << p_(i) << "\n";
    ofs.close();
    RCLCPP_INFO(get_logger(), "Saved params to %s", outp.c_str());

    return 0;
  }

private:
  Eigen::Isometry3d compute_model_fk(const std::vector<double> &q6, const Eigen::VectorXd &p) {
    robot_state_work_->setToDefaultValues();
    robot_state_work_->setJointGroupPositions(joint_group_, q6);
    robot_state_work_->update();
    Eigen::Isometry3d T = robot_state_work_->getGlobalLinkTransform(eef_link_);
    Eigen::Isometry3d tool = Eigen::Isometry3d::Identity();
    tool.translation() = Eigen::Vector3d(p(0), p(1), p(2));
    T = T * tool;
    return T;
  }

  double eval_cost(const Eigen::VectorXd &p_try) {
    double cost = 0.0;
    for (size_t k=0;k<samples_model_.size();++k) {
      std::vector<double> q6 = samples_model_[k].q;
      for (int j=0;j<6;++j) q6[j] += p_try(3+j);
      Eigen::Isometry3d Tm = compute_model_fk(q6, p_try);
      Eigen::Vector3d dp = samples_meas_[k].p_meas - Tm.translation();
      Eigen::Matrix3d Rerr = Tm.rotation().transpose() * samples_meas_[k].R_meas;
      Eigen::Vector3d drot = rotLog(Rerr);
      cost += dp.squaredNorm() + (w_rot_*drot).squaredNorm();
    }
    return cost;
  }

  // members
  std::string csv_model_, csv_meas_;
  std::vector<Sample> samples_model_;
  std::vector<Sample> samples_meas_;
  int N_{0};
  std::string eef_link_, group_name_;
  moveit::core::RobotModelPtr robot_model_;
  const moveit::core::JointModelGroup *joint_group_{nullptr};
  std::shared_ptr<moveit::core::RobotState> robot_state_;
  std::unique_ptr<moveit::core::RobotState> robot_state_work_;

  Eigen::VectorXd p_; // params
  double w_rot_, fd_eps_, lambda_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<LMCalib>();

  int ret = node->run();

  rclcpp::shutdown();
  return ret;
}