// lm_calib_dh_standard.cpp
// ROS2 node: calibrate UR5 using Standard DH parameters (not MDH).
// - reads two CSVs: csv_model (joint q) and csv_meas (measured TCP pose)
// - does LM optimization on 30 params: (dtheta, da, dalpha, dd, dbeta) per joint
// - FK uses Standard DH: A = RotZ(theta) * TransZ(d) * TransX(a) * RotX(alpha)
// - Outputs updated DH parameters to /tmp/dh_calib_result.txt
//
// Units: radians (angles), meters (lengths)

#include <rclcpp/rclcpp.hpp>
#include <Eigen/Dense>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <iomanip>
#include <stdexcept>
#include <cmath>

using Eigen::Matrix3d;
using Eigen::Vector3d;
using Eigen::Isometry3d;

struct Sample {
  std::vector<double> q; // 6 joints
  Vector3d p_meas;
  Matrix3d R_meas;
};

static std::vector<Sample> load_csv(const std::string &path) {
  std::vector<Sample> out;
  std::ifstream ifs(path);
  if (!ifs.is_open()) throw std::runtime_error("Cannot open CSV: " + path);
  std::string line;
  // try skip header
  if (!std::getline(ifs, line)) return out;
  bool header = false;
  for (char c : line) if (std::isalpha((unsigned char)c)) { header = true; break; }
  if (!header) { ifs.clear(); ifs.seekg(0); }
  while (std::getline(ifs, line)) {
    if (line.size() < 5) continue;
    std::stringstream ss(line);
    Sample s; s.q.assign(6,0.0);
    std::string tok;
    for (int i=0;i<6;i++){
      if (!std::getline(ss, tok, ',')) throw std::runtime_error("Bad CSV format (q)");
      s.q[i] = std::stod(tok);
    }
    std::string px,py,pz;
    if (!std::getline(ss, px, ',')) throw std::runtime_error("Bad CSV format (px)");
    if (!std::getline(ss, py, ',')) throw std::runtime_error("Bad CSV format (py)");
    if (!std::getline(ss, pz, ',')) throw std::runtime_error("Bad CSV format (pz)");
    s.p_meas = Vector3d(std::stod(px), std::stod(py), std::stod(pz));
    // optional quaternion
    std::string qx,qy,qz,qw;
    if (std::getline(ss, qx, ',')) {
      if (std::getline(ss, qy, ',') && std::getline(ss, qz, ',') && std::getline(ss, qw, ',')) {
        double dx=std::stod(qx), dy=std::stod(qy), dz=std::stod(qz), dw=std::stod(qw);
        Eigen::Quaterniond qq(dw, dx, dy, dz);
        s.R_meas = qq.toRotationMatrix();
      } else s.R_meas = Matrix3d::Identity();
    } else s.R_meas = Matrix3d::Identity();
    out.push_back(s);
  }
  return out;
}

static Vector3d rotLog(const Matrix3d &R) {
  Eigen::AngleAxisd aa(R);
  double ang = aa.angle();
  Vector3d ax = aa.axis();
  if (!std::isfinite(ang) || std::abs(ang) < 1e-12) return Vector3d::Zero();
  return ax * ang;
}

// Standard DH transform: A = RotZ(theta) * TransZ(d) * TransX(a) * RotX(alpha)
static Isometry3d dh_transform(double theta, double a, double alpha, double d, double beta) {
  // beta treated as small additional rotation about Z (like extra theta offset)
  double th = theta + beta;
  Isometry3d T = Isometry3d::Identity();
  // RotZ(th)
  T.rotate(Eigen::AngleAxisd(th, Eigen::Vector3d::UnitZ()));
  // TransZ(d)
  T.translate(Eigen::Vector3d(0.0, 0.0, d));
  // TransX(a)
  Isometry3d Tx = Isometry3d::Identity();
  Tx.translate(Eigen::Vector3d(a, 0.0, 0.0));
  T = T * Tx;
  // RotX(alpha)
  T.rotate(Eigen::AngleAxisd(alpha, Eigen::Vector3d::UnitX()));
  return T;
}

class LMCalibDHStandard : public rclcpp::Node {
public:
  LMCalibDHStandard(): Node("lm_calib_dh_standard") {
    this->declare_parameter<std::string>("csv_model","/home/hieuthns/ros2_ws/src/ur_sim/Data/ur5_model_dataset.csv");
    this->declare_parameter<std::string>("csv_meas","/home/hieuthns/ros2_ws/src/ur_sim/Data/ur5_meas_dataset.csv");
    this->declare_parameter<int>("max_iter",40);
    this->declare_parameter<double>("w_rot",1.0);
    this->declare_parameter<double>("fd_eps",1e-6);
    this->declare_parameter<double>("lambda",1e-3);
    this->declare_parameter<bool>("use_urdf_fallback", false);
  }

  int run() {
    csv_model_ = this->get_parameter("csv_model").as_string();
    csv_meas_  = this->get_parameter("csv_meas").as_string();
    int max_iter = this->get_parameter("max_iter").as_int();
    w_rot_ = this->get_parameter("w_rot").as_double();
    fd_eps_ = this->get_parameter("fd_eps").as_double();
    lambda_ = this->get_parameter("lambda").as_double();
    use_urdf_fallback_ = this->get_parameter("use_urdf_fallback").as_bool();

    RCLCPP_INFO(get_logger(), "CSV model: %s", csv_model_.c_str());
    RCLCPP_INFO(get_logger(), "CSV meas : %s", csv_meas_.c_str());

    try {
      samples_model_ = load_csv(csv_model_);
      samples_meas_  = load_csv(csv_meas_);
    } catch (const std::exception &e) {
      RCLCPP_ERROR(get_logger(), "Failed loading CSVs: %s", e.what());
      return 1;
    }
    if (samples_model_.size() != samples_meas_.size()) {
      RCLCPP_ERROR(get_logger(), "Model and Meas sample count mismatch (%zu vs %zu)", samples_model_.size(), samples_meas_.size());
      return 1;
    }
    N_ = static_cast<int>(samples_model_.size());
    if (N_ == 0) {
      RCLCPP_ERROR(get_logger(), "No samples loaded.");
      return 1;
    }
    RCLCPP_INFO(get_logger(), "Loaded %d samples", N_);

    // Acquire nominal DH: try URDF (not implemented robust extraction here) -> fallback to UR5 DH
    if (use_urdf_fallback_) {
      RCLCPP_INFO(get_logger(), "URDF extraction requested but not implemented: falling back to UR5 DH.");
    }
    load_ur5_dh_nominal();

    // parameter vector: 30 deltas (5 per joint) - order: [dth1, da1, dalpha1, dd1, db1, dth2, ...]
    p_.resize(30); p_.setZero();

    // initial RMSE
    double rmse_before = compute_rmse(p_);
    RCLCPP_INFO(get_logger(), "Initial RMSE (before calib): %.9f m", rmse_before);

    for (int iter=0; iter<max_iter; ++iter) {
      int m = N_ * 6;
      Eigen::VectorXd evec = Eigen::VectorXd::Zero(m);
      Eigen::MatrixXd J = Eigen::MatrixXd::Zero(m, p_.size());
      double cost = 0.0;

      for (int k=0;k<N_;++k) {
        Isometry3d Tm = fk_dh(samples_model_[k].q, p_);
        Vector3d pmod = Tm.translation();
        Matrix3d Rmod = Tm.rotation();
        Vector3d pmeas = samples_meas_[k].p_meas;
        Matrix3d Rmeas = samples_meas_[k].R_meas;
        Vector3d dp = pmeas - pmod;
        Matrix3d Rerr = Rmod.transpose() * Rmeas;
        Vector3d drot = rotLog(Rerr);
        Vector3d err_pos = dp;
        Vector3d err_rot = drot * w_rot_;
        int base = k*6;
        evec.segment<3>(base) = err_pos;
        evec.segment<3>(base+3) = err_rot;
        cost += err_pos.squaredNorm() + err_rot.squaredNorm();

        // numeric Jacobian (finite difference)
        for (int pj=0; pj<p_.size(); ++pj) {
          Eigen::VectorXd p_pert = p_;
          p_pert(pj) += fd_eps_;
          Isometry3d Tpert = fk_dh(samples_model_[k].q, p_pert);
          Vector3d pmod_p = Tpert.translation();
          Matrix3d Rmod_p = Tpert.rotation();
          Vector3d dp_p = samples_meas_[k].p_meas - pmod_p;
          Matrix3d Rerr_p = Rmod_p.transpose() * samples_meas_[k].R_meas;
          Vector3d drot_p = rotLog(Rerr_p);
          Vector3d dpos = (dp_p - dp) / fd_eps_;
          Vector3d drot_num = (drot_p - drot) / fd_eps_;
          J.block<3,1>(base, pj) = dpos;
          J.block<3,1>(base+3, pj) = drot_num * w_rot_;
        }
      }

      Eigen::MatrixXd A = J.transpose() * J;
      Eigen::VectorXd g = J.transpose() * evec;
      double gnorm = g.norm();
      RCLCPP_INFO(get_logger(), "[iter %d] cost=%.9f gnorm=%.6e lambda=%.3e", iter, cost, gnorm, lambda_);
      if (gnorm < 1e-9) break;

      Eigen::MatrixXd A_d = A;
      for (int i=0;i<A_d.rows();++i) A_d(i,i) += lambda_ * (A_d(i,i) > 0 ? A_d(i,i) : 1.0);
      Eigen::VectorXd dp = - A_d.ldlt().solve(g);
      Eigen::VectorXd p_new = p_ + dp;
      double cost_new = compute_cost(p_new);

      if (cost_new < cost) { p_ = p_new; lambda_ *= 0.7; }
      else { lambda_ *= 2.0; }

      if (dp.norm() < 1e-9) { RCLCPP_INFO(get_logger(), "dp tiny -> stop"); break; }
    }

    // output: updated DH (nominal + deltas) and deltas
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(9);
    oss << "# Updated DH parameters (theta_offset (rad), a (m), alpha (rad), d (m), beta (rad))\n";
    oss << "# delta values (same order) are also shown\n\n";
    for (int j=0;j<6;++j) {
      double th_nom = dh_nominal_[j][0];
      double a_nom  = dh_nominal_[j][1];
      double al_nom = dh_nominal_[j][2];
      double d_nom  = dh_nominal_[j][3];
      double b_nom  = dh_nominal_[j][4];
      double dth = p_(5*j+0);
      double da  = p_(5*j+1);
      double dal = p_(5*j+2);
      double dd  = p_(5*j+3);
      double db  = p_(5*j+4);
      oss << "joint " << (j+1) << " UPDATED: theta=" << (th_nom + dth) 
          << ", a=" << (a_nom + da) << ", alpha=" << (al_nom + dal)
          << ", d=" << (d_nom + dd) << ", beta=" << (b_nom + db) << "\n";
      oss << "joint " << (j+1) << " DELTA: dtheta="<<dth<<", da="<<da<<", dalpha="<<dal<<", dd="<<dd<<", dbeta="<<db<<"\n\n";
    }
    std::string out = oss.str();
    RCLCPP_INFO(get_logger(), "\n%s", out.c_str());
    std::ofstream ofs("/home/hieuthns/ros2_ws/src/ur_sim/Data/dh_calib_result.txt");
    ofs << out;
    ofs.close();
    double rmse_after = compute_rmse(p_);
    RCLCPP_INFO(get_logger(), "RMSE before=%.9f after=%.9f (m)", rmse_before, rmse_after);
    return 0;
  }

private:
  // UR5 standard DH nominal values (theta_offset, a, alpha, d, beta) - beta kept 0
  void load_ur5_dh_nominal() {
    dh_nominal_.clear();
    dh_nominal_.push_back({0.0,      0.0,        M_PI/2.0, 0.089159, 0.0});
    dh_nominal_.push_back({0.0,     -0.425,      0.0,      0.0,      0.0});
    dh_nominal_.push_back({0.0,     -0.39225,    0.0,      0.0,      0.0});
    dh_nominal_.push_back({0.0,      0.0,        M_PI/2.0, 0.10915,  0.0});
    dh_nominal_.push_back({0.0,      0.0,       -M_PI/2.0, 0.09465,  0.0});
    dh_nominal_.push_back({0.0,      0.0,        0.0,      0.0823,   0.0});
  }

  // FK using standard DH
  Isometry3d fk_dh(const std::vector<double> &q, const Eigen::VectorXd &p_try) {
    Isometry3d T = Isometry3d::Identity();
    for (int i=0;i<6;++i) {
      double th_nom = dh_nominal_[i][0];
      double a_nom  = dh_nominal_[i][1];
      double al_nom = dh_nominal_[i][2];
      double d_nom  = dh_nominal_[i][3];
      double b_nom  = dh_nominal_[i][4];
      double dth = p_try(5*i + 0);
      double da  = p_try(5*i + 1);
      double dal = p_try(5*i + 2);
      double dd  = p_try(5*i + 3);
      double db  = p_try(5*i + 4);
      // For revolute joint: theta = q[i] + theta_offset + dth
      double theta = q[i] + th_nom + dth;
      double a = a_nom + da;
      double alpha = al_nom + dal;
      double d = d_nom + dd;
      double beta = b_nom + db;
      Isometry3d A = dh_transform(theta, a, alpha, d, beta);
      T = T * A;
    }
    return T;
  }

  double compute_cost(const Eigen::VectorXd &p_try) {
    double cost = 0.0;
    for (int k=0;k<N_;++k) {
      Isometry3d Tm = fk_dh(samples_model_[k].q, p_try);
      Vector3d dp = samples_meas_[k].p_meas - Tm.translation();
      Matrix3d Rerr = Tm.rotation().transpose() * samples_meas_[k].R_meas;
      Vector3d drot = rotLog(Rerr);
      cost += dp.squaredNorm() + (w_rot_*drot).squaredNorm();
    }
    return cost;
  }

  double compute_rmse(const Eigen::VectorXd &p_try) {
    double sum = 0.0;
    int K = 0;
    for (int k=0;k<N_;++k) {
      Isometry3d Tm = fk_dh(samples_model_[k].q, p_try);
      Vector3d dp = samples_meas_[k].p_meas - Tm.translation();
      sum += dp.squaredNorm();
      K++;
    }
    if (K==0) return 0.0;
    return std::sqrt(sum / (3.0 * K));
  }

  // members
  std::string csv_model_, csv_meas_;
  std::vector<Sample> samples_model_, samples_meas_;
  int N_{0};
  std::vector<std::array<double,5>> dh_nominal_;
  Eigen::VectorXd p_;
  double w_rot_, fd_eps_, lambda_;
  bool use_urdf_fallback_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<LMCalibDHStandard>();
  int ret = node->run();
  rclcpp::shutdown();
  return ret;
}
