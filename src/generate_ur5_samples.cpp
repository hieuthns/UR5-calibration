#include <rclcpp/rclcpp.hpp>
#include <random>
#include <fstream>
#include <string>
#include <vector>

class UR5Sampler : public rclcpp::Node
{
public:
    UR5Sampler() : Node("ur5_sampler")
    {
        // Declare parameters
        this->declare_parameter<int>("n_samples", 60);
        this->declare_parameter<std::string>("output_csv", "/tmp/ur5_joint_samples_cpp.csv");

        int N = this->get_parameter("n_samples").as_int();
        std::string out_file = this->get_parameter("output_csv").as_string();

        // Joint names
        joint_names_ = {
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint"
        };

        // Default UR5 joint limits (radians)
        joint_limits_ = {
            {-2*M_PI, 2*M_PI},   // shoulder_pan
            {-2.0,    2.0},      // shoulder_lift
            {-2.0,    2.0},      // elbow
            {-2*M_PI, 2*M_PI},   // wrist1
            {-2.0,    2.0},      // wrist2
            {-2*M_PI, 2*M_PI}    // wrist3
        };

        generate_samples(N, out_file);
    }

private:
    std::vector<std::string> joint_names_;
    std::vector<std::pair<double,double>> joint_limits_;

    void generate_samples(int N, const std::string &filename)
    {
        std::ofstream file(filename);
        if (!file.is_open())
        {
            RCLCPP_ERROR(this->get_logger(), "Cannot open output file.");
            return;
        }

        // Write CSV header
        for (size_t i=0; i<joint_names_.size(); ++i)
        {
            file << joint_names_[i];
            if (i != joint_names_.size() - 1) file << ",";
        }
        file << "\n";

        std::random_device rd;
        std::mt19937 gen(rd());

        // Generate N joint configurations
        for (int i = 0; i < N; ++i)
        {
            std::vector<double> q;
            for (size_t j = 0; j < joint_limits_.size(); ++j)
            {
                std::uniform_real_distribution<> dis(
                    joint_limits_[j].first,
                    joint_limits_[j].second
                );
                double sample = dis(gen);
                q.push_back(sample);
            }

            // Save row
            for (size_t j=0; j<q.size(); ++j)
            {
                file << q[j];
                if (j != q.size()-1) file << ",";
            }
            file << "\n";

            RCLCPP_INFO(this->get_logger(), "Sample %d generated.", i+1);
        }

        file.close();

        RCLCPP_INFO(this->get_logger(), "Generated %d samples -> %s", N, filename.c_str());
    }
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<UR5Sampler>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
