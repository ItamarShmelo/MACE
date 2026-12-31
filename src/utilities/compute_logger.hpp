#ifndef COMPUTE_LOGGER_HPP
#define COMPUTE_LOGGER_HPP

#include <chrono>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <print>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>

namespace compton {

/// Appends the start and the duration of a calculation to
/// logs/compton_multigroup_<pid>.log in the current directory.  Does nothing if
/// that file cannot be written.
class ComputeLogger {
  public:
    ComputeLogger(std::string_view tag, std::string_view params)
        : tag_(tag),
          wall_t0_(std::chrono::steady_clock::now()),
          log_path_(std::format("logs/compton_multigroup_{}.log", ::getpid()))
    {
        std::error_code ignored;
        std::filesystem::create_directories("logs", ignored);
        std::ofstream file(log_path_, std::ios::app);
        if (!file) {
            return;
        }
        auto const now = std::chrono::system_clock::now();
        std::println(file, "{:%H:%M:%S} [compton] {}: {}", now, tag_, params);
    }

    void done()
    {
        std::ofstream file(log_path_, std::ios::app);
        if (!file) {
            return;
        }
        auto const t1 = std::chrono::steady_clock::now();
        double const elapsed =
            std::chrono::duration<double>(t1 - wall_t0_).count();
        auto const now = std::chrono::system_clock::now();
        std::println(
            file,
            "{:%H:%M:%S} [compton] {}: done in {:g} s",
            now,
            tag_,
            elapsed);
    }

  private:
    std::string tag_;
    std::chrono::steady_clock::time_point wall_t0_;
    std::string log_path_;
};

} // namespace compton

#endif
