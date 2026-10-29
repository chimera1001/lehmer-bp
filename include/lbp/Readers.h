// Readers.h — benchmark file readers (CSP and Pisinger knapsack formats).
// See for the formats.
//
// All readers tolerate CRLF line ends, tabs, commas and spaces as separators,
// and trailing blank lines. They never throw: they return false and set *err.
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "lbp/Instance.h"

namespace lbp {

// CSP format: "n", "c", then n lines "w_i d_i". Validates 0 < w_i <= c,
// d_i >= 1 and that exactly 2n numbers follow the header.
bool parseCsp(std::string_view text, Instance &out, std::string *err);
bool readCsp(const std::string &path, Instance &out, std::string *err);

// Pisinger format: a file holds many instances, each
//   <name>
//   n <n>
//   c <c>
//   z <z>
//   time <t>
//   <id>,<p>,<w>,<x>      (n lines, id = 1..n)
//   -----
// followed by a blank line. Validates ids, x in {0,1}, z = sum p_i x_i and
// sum w_i x_i <= c (the file's reported solution must be feasible and optimal
// in value; a violation is reported as an error).
bool parsePisinger(std::string_view text, std::vector<KnapsackInstance> &out,
                   std::string *err);
bool readPisinger(const std::string &path, std::vector<KnapsackInstance> &out,
                  std::string *err);

// readCsp + aggregate + classOf + the known optimum (when `opt` is given):
// the instance model of.
bool loadInstance(const std::string &path, Instance &out, std::string *err, const KnownOptima *opt = nullptr);

// Reads a whole file into *text. False (and *err) on failure.
bool readFile(const std::string &path, std::string &text, std::string *err);

}  // namespace lbp
