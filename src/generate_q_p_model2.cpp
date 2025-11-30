// src/generate_q_p_model_dh.cpp
// Generate dataset (q, p, quat) using STANDARD DH (NOT URDF / MoveIt)
// This ensures LM calibration matches EXACTLY the DH model.

#include <rclcpp/rclcpp.hpp>
#include <random>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <Eigen/Dense>

using namespace std;

class QPModelGeneratorDH : public rclcpp::Node
{
public:
  QPModelGeneratorDH()
  : Node("qp_model_generator_dh")
  {
    this->declare_parameter<int>("n_samples", 80);
    this->declare_parameter<std::string>("output_csv", "/tmp/ur5_model_dataset.csv");
  }

  void init()
  {
    N_ = this->get_parameter("n_samples").as_int();
    out_csv_ = this->get_parameter("output_csv").as_string();

    RCLCPP_INFO(get_logger(), "Generating MODEL dataset using DH, N=%d", N_);

    load_ur5_dh_nominal();
    rng_.seed(std::random_device{}());

    generate_and_save();
  }

private:
  int N_;
  std::string out_csv_;
  std::mt19937 rng_;

  // --------- DH nominal for UR5 (STANDARD DH) ----------
  std::vector<std::array<double,4>> dh_nominal_; // [theta_offset, a, alpha, d]

  void load_ur5_dh_nominal()
  {
    dh_nominal_.clear();

    // Standard DH from UR datasheet (theta, a, alpha, d)
    dh_nominal_.push_back({0.0,      0.0,        M_PI/2.0, 0.089159});
    dh_nominal_.push_back({0.0,     -0.425,      0.0,      0.0});
    dh_nominal_.push_back({0.0,     -0.39225,    0.0,      0.0});
    dh_nominal_.push_back({0.0,      0.0,        M_PI/2.0, 0.10915});
    dh_nominal_.push_back({0.0,      0.0,       -M_PI/2.0, 0.09465});
    dh_nominal_.push_back({0.0,      0.0,        0.0,      0.0823});

    RCLCPP_INFO(get_logger(), "Loaded UR5 Standard DH nominal.");
  }

  // -------- Standard DH Transform --------
  Eigen::Isometry3d dh_transform(double theta, double a, double alpha, double d)
  {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();

    // RotZ(theta)
    T.rotate(Eigen::AngleAxisd(theta, Eigen::Vector3d::UnitZ()));
    // TransZ(d)
    T.translate(Eigen::Vector3d(0,0,d));
    // TransX(a)
    T.translate(Eigen::Vector3d(a,0,0));
    // RotX(alpha)
    T.rotate(Eigen::AngleAxisd(alpha, Eigen::Vector3d::UnitX()));

    return T;
  }

  // ------------ FK using Standard DH ----------------
  Eigen::Isometry3d fk_dh(const std::vector<double> &q)
  {
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();

    for (size_t i=0;i<6;i++)
    {
      double theta = q[i] + dh_nominal_[i][0];
      double a     = dh_nominal_[i][1];
      double alpha = dh_nominal_[i][2];
      double d     = dh_nominal_[i][3];

      T = T * dh_transform(theta, a, alpha, d);
    }
    return T;
  }

  // ----------- Random q within [-pi, pi] ----------
  std::vector<double> sample_q()
  {
    std::uniform_real_distribution<double> U(-M_PI, M_PI);
    std::vector<double> q(6);
    for (int i=0;i<6;i++) q[i] = U(rng_);
    return q;
  }

  // ---------- Save CSV (q, px,py,pz, qx,qy,qz,qw) ----------
  void generate_and_save()
  {
    std::ofstream ofs(out_csv_);
    if (!ofs.is_open()) {
      RCLCPP_ERROR(get_logger(), "Cannot open output file: %s", out_csv_.c_str());
      return;
    }

    // header
    ofs << "q1,q2,q3,q4,q5,q6,px,py,pz,qx,qy,qz,qw\n";

    for (int i=0;i<N_; ++i)
    {
      auto q = sample_q();
      Eigen::Isometry3d T = fk_dh(q);

      Eigen::Vector3d p = T.translation();
      Eigen::Quaterniond quat(T.rotation());

      // write q
      for (int j=0;j<6;j++)
        ofs << q[j] << ",";
      // write position and quaternion
      ofs << p.x() << "," << p.y() << "," << p.z() << ",";
      ofs << quat.x() << "," << quat.y() << "," << quat.z() << "," << quat.w() << "\n";

      RCLCPP_INFO(get_logger(), "sample %d: pos = [%.3f %.3f %.3f]",
        i+1, p.x(), p.y(), p.z());
    }

    ofs.close();
    RCLCPP_INFO(get_logger(), "Saved DH MODEL dataset to %s", out_csv_.c_str());
  }
};

int main(int argc, char **argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<QPModelGeneratorDH>();
  node->init();
  rclcpp::shutdown();
  return 0;
}
