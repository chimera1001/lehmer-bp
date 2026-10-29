// Readers.cpp — CSP and Pisinger readers (format notes: BENCHMARK_INDEX.md).
#include "lbp/Readers.h"

#include <charconv>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace lbp {
namespace {

bool fail(std::string *err, const std::string &msg) {
  if (err) *err = msg;
  return false;
}

inline bool isSep(char ch) {
  return ch == ' ' || ch == '\t' || ch == ',' || ch == ';' || ch == '\r' || ch == '\n' ||
         ch == '\f' || ch == '\v';
}

// Splits one line into fields separated by any run of separators.
void splitFields(std::string_view line, std::vector<std::string_view> &f) {
  f.clear();
  size_t i = 0;
  while (i < line.size()) {
    while (i < line.size() && isSep(line[i])) ++i;
    size_t j = i;
    while (j < line.size() && !isSep(line[j])) ++j;
    if (j > i) f.push_back(line.substr(i, j - i));
    i = j;
  }
}

bool toInt(std::string_view s, int64_t &v) {
  auto r = std::from_chars(s.data(), s.data() + s.size(), v);
  return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

bool toDouble(std::string_view s, double &v) {
  // from_chars for double is available in GCC >= 11.
  auto r = std::from_chars(s.data(), s.data() + s.size(), v);
  return r.ec == std::errc() && r.ptr == s.data() + s.size();
}

// Line cursor over a text buffer; strips '\r'.
struct Lines {
  std::string_view text;
  size_t pos = 0;
  size_t lineno = 0;
  bool next(std::string_view &line) {
    if (pos >= text.size()) return false;
    size_t e = text.find('\n', pos);
    if (e == std::string_view::npos) e = text.size();
    line = text.substr(pos, e - pos);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    pos = e + 1;
    ++lineno;
    return true;
  }
};

bool isBlank(std::string_view line) {
  for (char ch : line)
    if (!isSep(ch)) return false;
  return true;
}

bool isSeparatorLine(std::string_view line) {
  size_t i = 0;
  while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
  return line.substr(i, 5) == "-----";
}

std::string stemOf(const std::string &path) {
  size_t s = path.find_last_of('/');
  std::string base = s == std::string::npos ? path : path.substr(s + 1);
  size_t dot = base.find_last_of('.');
  return dot == std::string::npos ? base : base.substr(0, dot);
}

}  // namespace

bool readFile(const std::string &path, std::string &text, std::string *err) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return fail(err, "cannot open " + path);
  std::ostringstream ss;
  ss << in.rdbuf();
  text = ss.str();
  return true;
}

bool parseCsp(std::string_view text, Instance &out, std::string *err) {
  std::vector<int64_t> v;
  std::vector<std::string_view> f;
  Lines lines{text};
  std::string_view line;
  if (text.size() >= 3 && text.substr(0, 3) == "\xEF\xBB\xBF") lines.pos = 3;  // UTF-8 BOM
  while (lines.next(line)) {
    splitFields(line, f);
    for (auto s : f) {
      int64_t x;
      if (!toInt(s, x))
        return fail(err, "line " + std::to_string(lines.lineno) + ": not an integer '" +
                             std::string(s) + "'");
      v.push_back(x);
    }
  }
  if (v.size() < 2) return fail(err, "missing n / c header");
  const int64_t n = v[0], c = v[1];
  if (n <= 0) return fail(err, "n must be positive");
  if (c <= 0) return fail(err, "c must be positive");
  if (static_cast<int64_t>(v.size()) != 2 + 2 * n)
    return fail(err, "expected " + std::to_string(2 * n) + " numbers after the header, found " +
                         std::to_string(v.size() - 2));
  out.c = c;
  out.w.resize(n);
  out.d.resize(n);
  for (int64_t i = 0; i < n; ++i) {
    out.w[i] = v[2 + 2 * i];
    out.d[i] = v[3 + 2 * i];
    if (out.w[i] <= 0 || out.w[i] > c)
      return fail(err, "item " + std::to_string(i + 1) + ": weight out of (0, c]");
    if (out.d[i] < 1) return fail(err, "item " + std::to_string(i + 1) + ": demand < 1");
  }
  return true;
}

bool readCsp(const std::string &path, Instance &out, std::string *err) {
  std::string text;
  if (!readFile(path, text, err)) return false;
  std::string e;
  if (!parseCsp(text, out, &e)) return fail(err, path + ": " + e);
  out.path = path;
  out.name = stemOf(path);
  return true;
}

bool loadInstance(const std::string &path, Instance &out, std::string *err, const KnownOptima *opt) {
  if (!readCsp(path, out, err)) return false;
  aggregate(out);
  out.cls = classOf(path);
  out.opt = -1;
  if (opt)
    if (const KnownOptimum *k = opt->find(out.name)) {
      out.opt = k->opt;
      out.best_lb = k->best_lb;
      out.best_ub = k->best_ub;
      out.opt_expected = k->expected;
    }
  if (out.opt > 0) out.opt_source = "bpplib";
  // the AI / ANI optima are known by construction (Delorme et al. W/c = L1, z* = L1 for AI, L1 + 1 for ANI)
  if (out.opt <= 0 && (out.cls == "AI" || out.cls == "ANI") && out.c > 0) {
    const int64_t W = out.totalWeight();
    const int64_t l1 = W / out.c + (W % out.c != 0);
    out.opt = out.cls == "AI" ? l1 : l1 + 1;
    out.opt_source = "construction";
  }
  return true;
}

bool parsePisinger(std::string_view text, std::vector<KnapsackInstance> &out, std::string *err) {
  Lines lines{text};
  std::string_view line;
  std::vector<std::string_view> f;
  auto where = [&]() { return "line " + std::to_string(lines.lineno) + ": "; };

  // Reads the next "key value" header line; returns the value token.
  auto header = [&](const char *key, std::string_view &val) -> bool {
    if (!lines.next(line)) return fail(err, where() + "unexpected end of file, expected '" + key + "'");
    splitFields(line, f);
    if (f.size() != 2 || f[0] != key) return fail(err, where() + "expected '" + key + " <value>'");
    val = f[1];
    return true;
  };

  out.clear();
  while (lines.next(line)) {
    if (isBlank(line) || isSeparatorLine(line)) continue;
    KnapsackInstance k;
    splitFields(line, f);
    if (f.size() != 1) return fail(err, where() + "expected an instance name");
    k.name = std::string(f[0]);

    std::string_view v;
    int64_t n;
    if (!header("n", v)) return false;
    if (!toInt(v, n) || n <= 0) return fail(err, where() + "bad n");
    if (!header("c", v)) return false;
    if (!toInt(v, k.c) || k.c < 0) return fail(err, where() + "bad c");
    if (!header("z", v)) return false;
    if (!toInt(v, k.z)) return fail(err, where() + "bad z");
    if (!header("time", v)) return false;
    if (!toDouble(v, k.time)) return fail(err, where() + "bad time");

    k.p.resize(n);
    k.w.resize(n);
    k.x.resize(n);
    int64_t zx = 0, wx = 0;
    for (int64_t i = 0; i < n; ++i) {
      if (!lines.next(line)) return fail(err, where() + "unexpected end of file in item list");
      splitFields(line, f);
      int64_t id, p, w, x;
      if (f.size() != 4 || !toInt(f[0], id) || !toInt(f[1], p) || !toInt(f[2], w) ||
          !toInt(f[3], x))
        return fail(err, where() + "expected 'id,p,w,x'");
      if (id != i + 1) return fail(err, where() + "item id out of sequence");
      if (p < 0 || w < 0) return fail(err, where() + "negative profit or weight");
      if (x != 0 && x != 1) return fail(err, where() + "x not in {0,1}");
      k.p[i] = p;
      k.w[i] = w;
      k.x[i] = static_cast<uint8_t>(x);
      if (x) {
        zx += p;
        wx += w;
      }
    }
    if (zx != k.z) return fail(err, k.name + ": z = " + std::to_string(k.z) + " but sum p x = " + std::to_string(zx));
    if (wx > k.c) return fail(err, k.name + ": reported solution exceeds c");
    // The block ends with a "-----" line, or the file ends.
    size_t save = lines.pos, saveno = lines.lineno;
    if (lines.next(line) && !isSeparatorLine(line) && !isBlank(line)) {
      lines.pos = save;
      lines.lineno = saveno;
      return fail(err, where() + "expected '-----' after " + k.name);
    }
    out.push_back(std::move(k));
  }
  if (out.empty()) return fail(err, "no instance found");
  return true;
}

bool readPisinger(const std::string &path, std::vector<KnapsackInstance> &out, std::string *err) {
  std::string text;
  if (!readFile(path, text, err)) return false;
  std::string e;
  if (!parsePisinger(text, out, &e)) return fail(err, path + ": " + e);
  return true;
}

}  // namespace lbp
