// src/generate_q_p_meas_dh.cpp
// Generate measurement CSV by adding noise to model CSV produced by DH FK.
// Does NOT use MoveIt / URDF.
// Input CSV must have header: q1,q2,q3,q4,q5,q6,px,py,pz,qx,qy,qz,qw
//
// Noise model:
//   - Gaussian noise on position
//   - Gaussian axis-angle noise on rotation
//   - TCP bias along measured local Z direction (optional)

#include <rclcpp/rclcpp.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <random>
#include <iomanip>
#include <Eigen/Dense>

class QPMeasGeneratorDH : public rclcpp::Node
{
public:
    QPMeasGeneratorDH() : Node("qp_meas_generator_dh")
    {
        this->declare_parameter<std::string>("input_csv", "/tmp/ur5_model_dataset.csv");
        this->declare_parameter<std::string>("output_csv", "/tmp/ur5_meas_dataset.csv");

        this->declare_parameter<double>("sigma_pos_mm", 3.0);
        this->declare_parameter<double>("sigma_rot_deg", 0.5);
        this->declare_parameter<double>("tcp_bias_mm", 0.0);
        this->declare_parameter<int>("random_seed", 0);
        this->declare_parameter<int>("log_every", 100);
    }

    void init()
    {
        input_csv_  = this->get_parameter("input_csv").as_string();
        output_csv_ = this->get_parameter("output_csv").as_string();

        sigma_pos_mm_ = this->get_parameter("sigma_pos_mm").as_double();
        sigma_rot_deg_ = this->get_parameter("sigma_rot_deg").as_double();
        tcp_bias_mm_ = this->get_parameter("tcp_bias_mm").as_double();
        random_seed_ = this->get_parameter("random_seed").as_int();
        log_every_ = this->get_parameter("log_every").as_int();

        RCLCPP_INFO(get_logger(),
            "Generating MEAS from MODEL (DH), pos_noise=%.3f mm rot_noise=%.3f deg bias=%.3f mm",
            sigma_pos_mm_, sigma_rot_deg_, tcp_bias_mm_);

        // RNG setup
        if (random_seed_ == 0) { std::random_device rd; rng_.seed(rd()); }
        else rng_.seed(random_seed_);

        pos_noise_dist_ = std::normal_distribution<double>(0.0, sigma_pos_mm_ / 1000.0);
        rot_noise_dist_ = std::normal_distribution<double>(0.0, sigma_rot_deg_ * M_PI / 180.0);
        uni_dist_ = std::uniform_real_distribution<double>(-1.0, 1.0);

        process_csv();
    }

private:
    std::string input_csv_, output_csv_;

    double sigma_pos_mm_, sigma_rot_deg_, tcp_bias_mm_;
    int random_seed_, log_every_;
    std::mt19937 rng_;
    std::normal_distribution<double> pos_noise_dist_;
    std::normal_distribution<double> rot_noise_dist_;
    std::uniform_real_distribution<double> uni_dist_;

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

        ofs << "q1,q2,q3,q4,q5,q6,px,py,pz,qx,qy,qz,qw\n";

        std::string line;
        if (!std::getline(ifs, line)) {
            RCLCPP_ERROR(get_logger(), "Input CSV empty.");
            return;
        }

        bool header = false;
        for (char c : line) if (std::isalpha((unsigned char)c)) header = true;
        if (!header) { process_line(line, ofs); }
        
        int count = 0;
        while (std::getline(ifs, line)) {
            if (line.empty()) continue;
            process_line(line, ofs);
            count++;
            if (count % log_every_ == 0)
                RCLCPP_INFO(get_logger(), "Processed %d lines", count);
        }

        RCLCPP_INFO(get_logger(), "Saved MEAS CSV to %s", output_csv_.c_str());
    }

    void process_line(const std::string &line, std::ofstream &ofs)
    {
        std::stringstream ss(line);
        std::string cell;

        std::vector<double> q(6);
        Eigen::Vector3d p;
        Eigen::Quaterniond quat;

        // ---------- READ q ----------
        for (int i=0; i<6; i++) {
            if (!std::getline(ss, cell, ',')) return;
            q[i] = std::stod(cell);
        }

        // ---------- READ POSITION ----------
        std::getline(ss, cell, ','); p.x() = std::stod(cell);
        std::getline(ss, cell, ','); p.y() = std::stod(cell);
        std::getline(ss, cell, ','); p.z() = std::stod(cell);

        // ---------- READ QUAT ----------
        double qx, qy, qz, qw;
        std::getline(ss, cell, ','); qx = std::stod(cell);
        std::getline(ss, cell, ','); qy = std::stod(cell);
        std::getline(ss, cell, ','); qz = std::stod(cell);
        std::getline(ss, cell, ','); qw = std::stod(cell);
        quat = Eigen::Quaterniond(qw, qx, qy, qz);

        // ===================================================
        // ADD POSITIONAL NOISE
        // ===================================================
        p.x() += pos_noise_dist_(rng_);
        p.y() += pos_noise_dist_(rng_);
        p.z() += pos_noise_dist_(rng_);

        // ===================================================
        // ADD TCP BIAS (move along TCP local z)
        // ===================================================
        if (tcp_bias_mm_ != 0.0) {
            Eigen::Vector3d local_z = quat * Eigen::Vector3d::UnitZ();
            p += local_z * (tcp_bias_mm_ / 1000.0);
        }

        // ===================================================
        // ADD ROTATION NOISE (axis-angle)
        // ===================================================
        double ang = rot_noise_dist_(rng_);
        if (fabs(ang) > 1e-12) {
            Eigen::Vector3d axis(uni_dist_(rng_), uni_dist_(rng_), uni_dist_(rng_));
            if (axis.norm() < 1e-8) axis = Eigen::Vector3d::UnitX();
            axis.normalize();
            Eigen::AngleAxisd aa(ang, axis);
            Eigen::Quaterniond qn(aa);
            quat = (quat * qn).normalized();
        }

        // ============= WRITE OUTPUT =============
        ofs << std::fixed << std::setprecision(9);
        for (double v : q) ofs << v << ",";
        ofs << p.x() << "," << p.y() << "," << p.z() << ",";
        ofs << quat.x() << "," << quat.y() << "," << quat.z() << "," << quat.w() << "\n";
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);

    auto node = std::make_shared<QPMeasGeneratorDH>();
    node->init();

    rclcpp::spin_some(node);
    rclcpp::shutdown();
    return 0;
}
