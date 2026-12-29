#pragma once

#include <map>

#include "arguments.h"

namespace vml::cli {

using MetricGroups = std::map<std::string, std::vector<std::string>>;
const MetricGroups& metric_groups();
std::string compare_help(std::string_view topic);
std::string concise_error(std::string error, const std::vector<std::string>& args);
std::string metric_directory(const std::string& key);
std::string shell_completion(const std::string& shell);
bool pick_metrics(CompareArguments& args);

}  // namespace vml::cli
