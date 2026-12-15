// Runtime inventory, no simulator or robot interface.
#include "g1_realtime_controller.hpp"
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
#include <chrono>
#include <thread>
static void tasks(const char* phase) {
    std::cout << phase;
    for (const auto& t:std::filesystem::directory_iterator("/proc/self/task")) {
        std::string name,wait;
        std::ifstream(t.path()/"comm") >> name;
        std::ifstream(t.path()/"wchan") >> wait;
        std::cout << ' ' << name << '/' << wait;
    }
    std::cout << '\n';
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    tasks("entry");
    {
        supermimic::OnnxPolicyRunner runner(argv[1],1);
        tasks("ready");
        std::vector<float> input(runner.input_dim()),out(supermimic::kNumJoints);
        runner.infer(input.data(),runner.input_dim(),out.data());
        tasks("inferred");
    }
    tasks("destroyed");
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    tasks("after_200ms");
}
