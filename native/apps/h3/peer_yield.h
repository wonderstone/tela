// Asking sibling resident services on this machine to release their GPU weights before a cold load (implemented in
// serve.cpp next to the server's socket layer).
#pragma once

#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace h3::cli {

struct PeerYield {
  int port = 0;
  bool reached = false;  // connected and got an HTTP status line back
  int status = 0;
  double ms = 0.0;
  std::string error;
};

// POST <path> to 127.0.0.1:<port> for every port, all in parallel: connect_ms bounds each connect (a closed port costs at
// most that), reply_ms bounds the wait for the status line (a peer finishing a render answers late). Never throws for a
// peer that is down; the results say what happened.
std::vector<PeerYield> yield_peers(const std::vector<int>& ports, const std::string& path, int connect_ms, int reply_ms);

inline nlohmann::json peer_yield_json(const std::vector<PeerYield>& results) {
  nlohmann::json out = nlohmann::json::array();
  for (const PeerYield& r : results) {
    nlohmann::json e = {{"port", r.port}, {"reached", r.reached}, {"ms", r.ms}};
    if (r.reached) e["status"] = r.status;
    if (!r.error.empty()) e["error"] = r.error;
    out.push_back(std::move(e));
  }
  return out;
}

}  // namespace h3::cli
