// lbp — the command line of Lehmer branch-and-price (Ataei, "Entropic Column Generation and Lehmer Branch-and-Price for Bin
// Packing Problem").
//
//   lbp INSTANCE [--time-limit S] [--threads N] [--deterministic] [--preset NAME] [--set KEY=VALUE ...]
//               [--certificate DIR] [--csv FILE] [--label L] [--log N] [--known-optima FILE]
//               [--nodes-csv FILE] [--logs PREFIX] [--ensemble-csv FILE] [--ensemble-cap S] [--ensemble-oneshot] [--theorem-pass]
//   lbp --header        the CSV header
//   lbp --presets       the preset names
//   lbp --version | --help
//
// INSTANCE is a file in the cutting-stock (CSP) format of BPPLIB: the number of item types n, the capacity c, then n lines
// "weight demand". The preset is applied first and every --set after it, in the order given (docs/options.md lists every key).
// Prints the optimum (or the best packing and the lower bound), the time and the closure; --csv writes the full result row.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <sys/resource.h>
#include <sys/stat.h>
#include <vector>

#include "lbp/BranchPrice.h"
#include "lbp/Instance.h"
#include "lbp/Post21.h"
#include "lbp/Readers.h"
#include "lbp/Threads.h"

#ifndef LBP_VERSION
#define LBP_VERSION "1.0.1"
#endif

namespace {

const char *const kPfNames[] = {"SS-1", "SS-1.5", "SS-2", "MBS'-1.5", "MBS'-2", "subset-sum-n", "FFD", "BFD"};
const char *const kPfCols[] = {"ss1", "ss1_5", "ss2", "mbs1_5", "mbs2", "ssn", "ffd", "bfd"};
std::string pfHeader() {
  std::string h;
  for (const char *c : kPfCols) h += std::string(",pf_t_") + c;
  for (const char *c : kPfCols) h += std::string(",pf_ub_") + c;
  return h;
}

std::string pfRow(const lbp::cg::InitData &D) {
  std::string r;
  char b[64];
  for (int pass = 0; pass < 2; ++pass)
    for (const char *nm : kPfNames) {
      size_t k = 0;
      while (k < D.runs.size() && D.runs[k] != nm) ++k;
      if (pass == 0) std::snprintf(b, sizeof b, ",%.6f", k < D.run_t.size() ? D.run_t[k] : -1.0);
      else std::snprintf(b, sizeof b, ",%lld", (long long) (k < D.run_ub.size() ? D.run_ub[k] : -1));
      r += b;
    }
  return r;
}

const char *kBpHeader =
    "instance,class,n,c,N_max,opt_known,ub_final,lb_final,solved,time_s,nodes,polluted_nodes,pair_branches,column_branches,"
    "dives,cover_heur_improvements,root_gap,cg_iters_total,cols_total,dp_passes,certificates,fknap_calls,"
    "fknap_calls_mean_polluted,fknap_calls_max_node,threads,deterministic,config_id,"
    "status,mismatch,D,lb_L1,lb_L2,ub_portfolio,lb_root,z_root,ub_root,root_closed,root_closed_by,root_status,root_iters,"
    "n_col_root,n_exact_root,time_root_s,time_portfolio_s,time_primal_s,time_tree_cg_s,integral_nodes,pruned_nodes,max_depth,"
    "dive_nodes,dive_prunes_budget,dive_prunes_slack,dive_improvements,cover_calls,cover_mip,cover_greedy,items_fixed,cols_fixed,"
    "warm_starts,cold_starts,exact_calls_total,pool_size,solution_valid,trivial,primal_skipped,primal_iters,tree_iters,pair_capped,lp,"
    "cover_lp,early_node,portfolio,count_branches,enum_calls,enum_closed,enum_capped,enum_ip_limit,enum_improvements,enum_max,"
    "time_enum_s,time_cover_s,time_dives_s,enum_root_verdict,enum_root_beta,enum_root_size,enum_root_t_kernel_s,enum_root_t_ip_s,"
    "max_queue,rebuilt_nodes,peak_rss_mb,enum_cache_hits,cover_mode,count_branching,enum_finish,lp_infeasible_nodes,slack_auto,slack_auto_sigma,time_root_full_s,"
    "finish,gf_calls,gf_closed,gf_capped,gf_ip_limit,gf_ip_size,gf_improvements,gf_max_arcs,time_gf_graph_s,time_gf_ip_s,gf_root_verdict,"
    "gf_root_sigma,gf_root_arcs,gf_root_vertices,gf_root_carcs,gf_root_t_graph_s,gf_root_t_ip_s,gf_root_sizes,gf_node_root_sizes,"
    "gf_cuts_status,gf_cuts_lb,gf_cuts_added,gf_cuts_rounds,time_gf_cuts_s,cut_nodes,cut_node_proofs,time_cut_nodes_s,"
    "fix,fix_eps,fix_weights,fix_calls,fix_closed_empty,fix_closed_coverage,fix_closed_lp,fix_ip_infeasible,fix_ip_optimal,fix_ip_packing,"
    "fix_ip_limit,fix_too_large,fix_infeasible_dual,fix_errors,fix_rounds_total,time_fix_lp_s,time_fix_graph_s,time_fix_arclp_s,time_fix_ip_s,"
    "fix_root_verdict,fix_root_rounds,fix_root_arcs_members,fix_root_arcs_final,fix_root_t_lp_s,fix_root_t_graph_s,fix_root_t_arclp_s,"
    "fix_root_t_ip_s,"
    "fix_nodes,cert_sigma0,search,slice,root_share,alt_end,alt_slices_primal,alt_slices_proof,alt_units_primal,alt_units_proof,"
    "time_alt_s,time_alt_primal_s,time_alt_proof_s,time_root_cuts_s,time_root_build_s,time_root_fix_s,time_root_ip_s,time_root_dives_s,"
    "g_arcs_full,g_arcs_sigma,g_arcs_members,g_arcs_final,"
    "space,fixlp,arc_tests,cuts,g_lp_solves,g_lp_iters,g_lp_z,time_g_lp_s,g_fix_rounds,g_fix_infeasible,g_fix_removed,time_g_fix_s,"
    "g_arc_tested,g_arc_removed,g_arc_removed_arcs,time_g_arc_s,dfs_nodes,dfs_max_depth,dfs_backtracks,dfs_restarts,time_dfs_s,"
    "node_gfix,node_gfix_closed,node_gfix_removed,node_gip,node_gip_closed,cg_iters_g,time_price_g_s,cg_iters_k,time_price_k_s,"
    "g_max_cutwidth,g_mean_max_cutwidth,g_mean_cutwidth,g_max_bits,g_bb_nodes,g_bb_capped,g_lp_safeguard,split,cpu_s,"
    "gc_status,gc_rounds,gc_added,gc_active,gc_z_first,gc_z_last,time_gc_s,gc_node_calls,gc_node_rounds,gc_node_proofs,time_gc_nodes_s,"
    "dag_calls,time_dag_s,g_heur_calls,g_heur_hits,"
    "cg_iters_gfilter,time_price_gfilter_s,space_graph_max,slice_growth,diag_zg_root_gap,diag_last_gap,diag_frac_arcs,diag_node_t_total_s,"
    "diag_node_t_pricing_s,diag_node_t_lp_s,diag_node_t_fix_s,diag_node_t_cuts_s,diag_node_t_dives_s,gfilter_exact,"
    "root_cert,cert_packing,cert_bound,cert_farkas,cert_integer,cert_mip,unresolved_nodes,unresolved_why,art_left_nodes,farkas_calls,"
    "farkas_certified,farkas_cols,time_farkas_s,opt_source,opt_used,farkas_why,"
    "zg,proof_gate,zg_gate,zg_gate_arcs,zg_end,slice_overrun_max_s,time_zg_tree_s,time_zg_proof_s,zg_slices_tree,zg_slices_proof,zg_units_proof,"
    "zg_preempted,zg_switch_arcs,zg_switch_t_s,slice0,slice_cap,farkas_time,"
    "preset,preset_branch,gip,gcheck_calls,gcheck_infeasible,gcheck_feasible,gcheck_limit,time_gcheck_s,cert_gcheck,gip_dumps,tree_overrun_max_s,"
    "zg_worker2,time_zg_worker2_s,node_stop,target_stops,target_requeued,"
    "node_pricer,sg_status,sg_item_arcs,sg_arcs,sg_vertices,sg_mb,time_sg_build_s,node_probe,probe_nodes,probe_prunable,probe_below,"
    "probe_converged,probe_iters_cap,probe_time_cap,probe_other,time_probe_s,sg_nodes,sg_compacted,time_sg_filter_s,mask_calls,"
    "mask_mean_share,mask_closed,mask_evicted,mask_dropped,time_mask_s,mask_peak_mb,dec_nodes,dec_pruned,dec_target,dec_safeguard,"
    "dec_resolution,dec_other,cert52_calls,cert52_cols,time_cert52_s,pricer_tarc_s,pricer_tcell_s,auto_sigma_nodes,auto_window_nodes,"
    "auto_dive_sigma,auto_dive_window,time_dive_sigma_s,time_dive_window_s,win_dp_runs,win_calls,precision,safeguard,prec_nodes,prec_pruned,"
    "prec_target,prec_safeguard,prec_resolution,prec_other,prec_iters,prec_lp,dec_sg_stall,dec_sg_tight,dec_sg_time,"
    "split_tree_nodes,split_dive_nodes,split_fallback,split_calls,split_enum_nodes,split_capped,split_bigK,split_cols,split_maxK,split_meanK,"
    "time_split_s,time_split_dp_s,time_split_enum_s,split_cuts,cut_root_rounds,cut_root_added,cut_root_active,cut_root_status,cut_root_lift,"
    "time_cut_root_s,cut_root_proof,cut_node_calls,cut_node_rounds,cut_node_added,cut_node_prunes,time_cut_node_s,cut_max_active,cut_node_outcomes,"
    "root_restarts,restarts,restart_distinct,restart_found,time_restarts_s,residual_exact,resid_calls,resid_found,resid_infeasible,resid_limit,"
    "time_resid_s,dive_nodes_sigma0,dive_sigma0_skipped,pf_sigma0_skip,dec_sg_iters,closures_capped,closures_fallback,split_fb_calls,split_fb_kdp,split_fb_bb,split_fb_timeout,time_split_fb_s";

// the extra bp.csv columns, in this order (BpResult:x21; empty when not set)
const char *const kT21Cols[] = {
    "W", "M1", "z0", "sigma0", "z_lp", "ceil_zlp", "irup", "gap0", "pf_attainer", "pf_attain_set", "pf_skipped", "pf_closed", "pf_order",
    "dive_score", "root_heur_rounds", "root_misprices", "root_cols_per_iter", "root_alpha_end", "root_centre", "root_harvest", "root_doi_cols",
    "root_doi_used", "root_t_lp_s", "root_t_pricing_s", "root_t_pr_kernel_s", "root_t_pr_window_s", "root_t_pr_heur_s", "root_t_pr_graph_s",
    "root_tau", "root_lb_farley", "root_lb_lagr", "root_it_gap2", "root_it_gap4", "root_it_gap6", "root_pricer", "root_k", "nu_wm1", "dwm1_zlp",
    "leh_dpi", "lb_source", "cut_root_sep3", "cut_root_sep4", "cut_root_sep5", "cut_node_sep3", "cut_node_sep4", "cut_node_sep5", "t_cut_sep_s",
    "cut_root_lb_max", "split_K_median", "split_K_max", "t_split_cuts_s", "split_cols_per_call", "t_lp_total_s", "lp_iters_total",
    "t_pricing_total_s", "t_pr_kernel_s", "t_pr_window_s", "t_pr_fknap_s", "t_pr_dpfb_s", "t_pr_bb_s", "t_pr_graph_s", "t_pr_heur_s",
    "exact_calls_all", "heur_rounds_all", "misprices_all", "harvest_all", "rcfix_removed_all", "slack_filtered_all", "prec_eps_min",
    "scale_bits_min", "check_calls", "lp_retries_all", "nodes_per_s", "sb_nodes", "sb_cgs", "sb_pruned", "t_sb_s", "dive_share_skipped", "inc_who",
    "inc_source", "t_inc_s", "t_proof_s", "uncertified_closures", "nodes_hash", "dec_nu_farley_form", "rig_kp1_mean", "rig_kp1_sd",
    "rig_kpp1_mean", "rig_kpp1_sd", "fisher_inst_s0.5", "fisher_inst_s1", "fisher_inst_s2", "fisher_inst_s4", "fisher_res_s0.5", "fisher_res_s1",
    "fisher_res_s2", "fisher_res_s4", "ens_status", "t_ensemble_s", "ens_ops", "ens_clipped", "ens_vstar_lo", "ens_vstar_hi", "ens_farley_exact",
    "ens_logN", "ens_capped", "ens_effN_1000", "ens_cost_ratio", "ens_t_pass_s", "ens_t_exact_s", "ens_Nstar", "ens_Nstar_status", "ens_coarse_g",
    "ens_coarse_lb", "ens_coarse_t_s", "ens_oneshot_s", "ens_oneshot_rho", "ens_oneshot_Urho", "ens_oneshot_cols", "ens_oneshot_val", "ens_oneshot_bound",
    "ens_oneshot_verdict", "thm_status", "t_theorem_s", "thm_sigma", "thm_patterns", "thm_paths", "thm_fix_status", "thm_fix_obj", "t_fix69_s",
    "below_T_nodes", "below_T_iters", "tmp_nodes", "tmp_changed", "pf_c_cap", "p97_rounds", "p97_lift_max", "dec_item_prunes", "check_dag_paths",
    // (k-best pricing, cuts, P1 / P2, interleaving)
    "price_k", "root_kbest_offered", "kbest_offered_all", "tree_cols_per_iter", "cut_nodes", "cut_nodes_enabled", "cuts_to_tree", "cut_loop",
    "cut_sep_capped", "rm_status", "rm_cols", "rm_limit_s", "t_rm_s", "pps_on", "pps_seeds", "pps_seed_m_min", "pps_seed_m_max", "pps_patterns", "pps_recover_guided", "pps_recover_guided_ok", "pps_found", "pps_found_by", "pps_moves", "pps_merges",
    "pps_merge_tries", "pps_consolidations", "pps_recover_partial", "pps_recover_partial_ok", "pps_shifts", "pps_shift_fail", "pps_recovers", "pps_recover_found", "pps_recover_inf", "pps_recover_zero", "pps_recover_capped",
    "pps_recover_items_mean", "pps_recover_items_max", "pps_inf_by_size", "pps_restarts", "pps_dfs_nodes", "pps_word_ops", "pps_m_start", "pps_m_min",
    "pps_m_end", "pps_m_events", "pps_t_s", "pps_work_s", "pps_work_found", "t_pps_found_s", "t_pps_setup_s", "il_on", "il_mode", "il_slices_p",
    "il_slices_t", "il_t_p_s", "il_t_t_s", "il_work_p", "il_work_t", "il_closed_by", "thm_p107_types",
    // (exchange reductions at σ = 0; price_k_dive)
    "xred", "xred_status", "xred_rules_x0", "xred_rules_x1", "xred_rules_x2", "xred_rules_x2q3", "xred_rules_x3", "xred_rules_x4", "xred_false_zeros",
    "xred_false_ones", "xred_exact_dps", "xred_fixed_bins", "xred_residual", "xred_residual_types", "xred_verdict", "xred_decided_by", "xred_dfs_nodes",
    "xred_s", "xred_t_dfs_s", "xred_work", "xred_cap", "xred_inner_status", "xred_inner_closed_by", "xred_inner_cert", "xred_inner_nodes",
    "xred_t_inner_s", "xcheck", "xcheck_why", "t_xcheck_s", "xred_node_runs", "xred_node_prunes", "xred_node_fix_nodes", "xred_node_fixed_bins",
    "xred_node_x3", "xred_node_false", "xred_node_capped", "t_xred_nodes_s", "price_k_dive", "xred_dfs_capped", "xred_reduced_root", "xsearch", "xsearch_nodes", "xsearch_memo",
    "xsearch_rules", "xsearch_depth", "xsearch_s", "xsearch_cap", "xsearch_capped", "xsearch_blocker", "xsearch_slice0_budget", "xsearch_late_budget", "xsearch_late_status", "xsearch_late_nodes", "xsearch_late_s",
    "xsearch_blocker_branches", "xsearch_blocker1",
    "xsearch_blocker2", "xsearch_mrv_branches", "xsearch_blocker_capped", "t_xsearch_fix_s", "t_xsearch_blocker_s", "t_xsearch_mrv_s",
    // E1d (xsearch_diag): the first descent of xsearch
    "xd_large_root", "xd_pre_tri", "xd_pre_large_fixed", "xd_depth", "xd_end", "xd_end_detail", "xd_blocker_steps", "xd_tri", "xd_large_fixed",
    "xd_res_size", "xd_res_large", "xd_res_large_counts", "xd_steps",
    // (backdoor peeling at σ = 0; the σ = 0 portfolio order)
    "bd", "pf_sigma0_first", "pf_path", "t_pf_rest_s", "bd_status", "bd_budget_s", "bd_s", "bd_D", "bd_D_size", "bd_depth", "bd_ranks", "bd_scores",
    "bd_runner_up", "bd_step_bins", "bd_evals", "bd_nodes", "bd_rollouts", "bd_rollout_evals", "bd_finishes", "bd_cache_hits", "bd_resid",
    "bd_xs_nodes", "bd_base_bins", "bd_exempt_max", "bd_false_zeros", "bd_false_ones", "bd_exact_dps", "bd_rules_x1", "bd_rules_x2", "bd_rules_u",
    "bd_exempts", "bd_rejects", "bd_root_cands", "bd_root_scored", "bd_root_best", "bd_root_second", "bd_t_children_s", "bd_t_score_s",
    "bd_t_rollout_s", "bd_t_finish_s",
    // the centre / sign fix switch, bound evaluations at a wrong-signed dual vector, closures resting on one
    "centre_fix", "sign_bad_evals", "closures_wrongsign"};
const char *const kThKeys[] = {"t61", "c62", "t64", "t64a", "l52p", "p67v", "p69", "d610", "f610", "p97", "l99", "l98e", "l81", "t82", "t83",
                               "c84", "t86", "t88", "l810", "c102", "c102p", "s111", "cert", "l106", "p107"};
std::string t21Header() {
  std::string h;
  for (const char *c : kT21Cols) h += std::string(",") + c;
  for (const char *k : kThKeys) for (const char *x : {"_chk", "_viol", "_worst"}) h += std::string(",th_") + k + x;
  return h;
}
std::string t21Row(const lbp::bp::BpResult &R) {
  std::string r;
  auto get = [&](const std::string &k) {
    auto it = R.x21.find(k);
    std::string v = it == R.x21.end() ? std::string() : it->second;
    for (char &ch : v) if (ch == ',') ch = ';';
    return v;
  };
  for (const char *c : kT21Cols) r += "," + get(c);
  for (const char *k : kThKeys) for (const char *x : {"_chk", "_viol", "_worst"}) r += "," + get(std::string("th_") + k + x);
  return r;
}

// peak resident set (VmHWM, MB) of this process
double peakRssMb() {
  FILE *f = std::fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  double v = -1;
  while (std::fgets(line, sizeof line, f))
    if (!std::strncmp(line, "VmHWM:", 6)) { v = std::atof(line + 6) / 1024.0; break; }
  std::fclose(f);
  return v;
}


// ---------------------------------------------------------------- command line
const char *const kPresets[][2] = {
    {"default", "LBP, the configuration of the paper (Table 1): tools-after-portfolio + backdoor peeling + the tools right after FFD / BFD"},
    {"tools-after-portfolio", "Table 7, \"+ reductions and search\": engine + the reductions and the search at a sigma = 0 root, in two slices"},
    {"tools-one-slice", "engine + the reductions and the search at a sigma = 0 root, one slice"},
    {"engine", "Tables 5 and 7, \"branch-and-price engine\": LBP without the perfect-packing tools"},
    {"engine-ablation", "Table 8, \"engine default\": the default of the ablation (engine with one column per window call, cut rounds at every node, a time cap on node column generation)"},
    {"root-cut-loop", "an earlier engine configuration (the root cut loop, dives and restarts)"},
    {"split-pricer", "an earlier engine configuration (type-split pricing, cuts at the root and at target nodes)"},
    {"decision-stop", "an earlier engine configuration (the decision stop, precision mode, automatic node pricer)"},
    {"sigma-branch", "the first two-branch configuration (sigma = 0 / sigma > 0 from the portfolio's UB)"},
    {"none", "no preset: the defaults of the individual keys"}};

void usage(FILE *f) {
  std::fprintf(f,
               "usage: lbp INSTANCE [--time-limit S] [--threads N] [--deterministic] [--preset NAME] [--set KEY=VALUE ...]\n"
               "                    [--certificate DIR] [--csv FILE] [--label L] [--log N] [--known-optima FILE]\n"
               "                    [--nodes-csv FILE] [--logs PREFIX] [--ensemble-csv FILE] [--ensemble-cap S] [--ensemble-oneshot]\n"
               "                    [--theorem-pass]\n"
               "       lbp --header | --presets | --version | --help\n"
               "  INSTANCE           cutting-stock format: n, c, then n lines \"weight demand\" (BPPLIB's CSP files)\n"
               "  --time-limit S     wall-clock limit in seconds (default 600)\n"
               "  --threads N        threads (default 1); --deterministic: one tree worker, reproducible bit for bit\n"
               "  --preset NAME      default (the paper's configuration) | tools-after-portfolio | engine | engine-ablation | ... | none\n"
               "                     (lbp --presets); applied before every --set\n"
               "  --set KEY=VALUE    any key of docs/options.md, applied in the order given\n"
               "  --certificate DIR  write DIR/result.txt, DIR/packing.txt and, when the perfect-packing tools ran, the reduction\n"
               "                     certificate DIR/xred_<instance>.log; check it with: xcheck DIR INSTANCE\n"
               "  --csv FILE         append the full result row to FILE (the header first if FILE is new); '-': the row on stdout\n"
               "  --label L          the config_id column (default: the preset's name)\n"
               "  --known-optima F   CSV of known optima (default: paper/known_optima.csv of the source tree) for the mismatch check\n"
               "  --log N            progress on stderr (1: one line per node, 2: per column-generation iteration); env LBP_LOG\n"
               "  --nodes-csv FILE   one row per tree node;  --logs PREFIX: PREFIX.{root_iters,cuts,events}.csv\n"
               "  --ensemble-csv F, --ensemble-cap S, --ensemble-oneshot, --theorem-pass: the post-solve entropic and numerical-check passes\n");
}

std::string closureText(const lbp::bp::BpResult &R, bool trivial) {
  const std::string &b = R.root_closed_by;
  if (R.status != "optimal") return "open (" + R.status + ")";
  if (trivial) return "root: the heuristic portfolio's packing attains max(L1, L2)";
  if (b == "bound") return "root: the certified bound of the root column generation meets the incumbent (Definition 1 (i)-(ii))";
  if (b == "primal") return "root: a packing of the primal heuristics attains the certified root bound (Definition 1 (i))";
  if (b == "cuts") return "root: the certified bound with rank-1 cuts meets the incumbent (Definition 1 (ii))";
  if (b == "xred-x0") return "root: reduction certificate, an item without a completion: no perfect packing (Definition 1 (iv))";
  if (b == "xred-xsearch") return "root: reduction certificate, the reductions and the search decide the perfect packing (Definition 1 (iv))";
  if (b == "xred-backdoor") return "root: a perfect packing found by backdoor peeling, checked bin by bin (Definition 1 (i), (iv))";
  if (b == "xred-empty") return "root: reduction certificate, the reductions alone pack every item (Definition 1 (iv))";
  if (b == "xred-solver") return "root: the reductions, then branch-and-price on the reduced instance";
  if (R.nodes > 0) return "tree: " + std::to_string(R.nodes) + " nodes, every node closed by the certification rule (Definition 1)";
  return b.empty() ? std::string("root") : "root: " + b;
}

bool mkdirs(const std::string &d) {
  std::string cur;
  for (size_t i = 0; i <= d.size(); ++i) {
    if (i == d.size() || d[i] == '/') {
      if (!cur.empty() && mkdir(cur.c_str(), 0777) != 0 && errno != EEXIST) return false;
    }
    if (i < d.size()) cur += d[i];
  }
  return true;
}

bool writeCertificate(const std::string &dir, const lbp::Instance &in, const lbp::bp::BpResult &R, const std::string &preset, bool trivial) {
  FILE *f = std::fopen((dir + "/result.txt").c_str(), "w");
  if (!f) return false;
  std::fprintf(f, "lbp-certificate 1\nsolver lbp %s\npreset %s\ninstance %s\ntypes %zu\nitems %lld\ncapacity %lld\nstatus %s\nub %lld\nlb %lld\n"
               "lb_L1 %lld\nlb_L2 %lld\nlb_root %lld\nroot_cert %s\nroot_closed_by %s\ntrivial %d\nnodes %ld\ntime_s %.4f\nsolution_valid %d\n",
               LBP_VERSION, preset.c_str(), in.name.c_str(), in.n(), (long long) in.totalDemand(), (long long) in.c, R.status.c_str(),
               (long long) R.ub, (long long) R.lb, (long long) R.init.l1, (long long) R.init.l2, (long long) R.lb_root,
               R.root_cert.empty() ? "-" : R.root_cert.c_str(), R.root_closed_by.empty() ? "-" : R.root_closed_by.c_str(), trivial ? 1 : 0,
               R.nodes, R.time, R.solution_valid ? 1 : 0);
  std::fclose(f);
  f = std::fopen((dir + "/packing.txt").c_str(), "w");
  if (!f) return false;
  std::fprintf(f, "# %s: %zu bins of capacity %lld, one bin per line (the item weights)\n", in.name.c_str(), R.solution.size(), (long long) in.c);
  for (const auto &bin : R.solution) {
    bool first = true;
    for (size_t i = 0; i < bin.size() && i < in.n(); ++i)
      for (int32_t k = 0; k < bin[i]; ++k) { std::fprintf(f, first ? "%lld" : " %lld", (long long) in.w[i]); first = false; }
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  return true;
}

}  // namespace

int main(int argc, char **argv) {
  using namespace lbp;
  std::string csp, label, nodesCsv, logs, preset, certDir, csvPath, knownPath;
  bp::EnsembleOptions eo;
  bool ens = false, thm = false, header = false;
  std::vector<std::string> sets;
  bp::BpOptions o;
  int threads = 1;
  o.time_limit = 600;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) { std::fprintf(stderr, "lbp: %s needs a value\n", a.c_str()); std::exit(2); }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") { usage(stdout); return 0; }
    else if (a == "--version") { std::printf("lbp %s\n", LBP_VERSION); return 0; }
    else if (a == "--presets") { for (const auto &p : kPresets) std::printf("%-22s %s\n", p[0], p[1]); return 0; }
    else if (a == "--header") header = true;
    else if (a == "--threads") threads = std::atoi(next().c_str());
    else if (a == "--deterministic") o.deterministic = true;
    else if (a == "--time-limit") o.time_limit = std::atof(next().c_str());
    else if (a == "--preset") preset = next();
    else if (a == "--set") sets.push_back(next());
    else if (a == "--certificate") certDir = next();
    else if (a == "--csv") csvPath = next();
    else if (a == "--label") label = next();
    else if (a == "--known-optima") knownPath = next();
    else if (a == "--nodes-csv") nodesCsv = next();
    else if (a == "--log") o.log = std::atoi(next().c_str());
    else if (a == "--ensemble-csv") { ens = true; eo.csv = next(); }
    else if (a == "--ensemble") ens = true;
    else if (a == "--ensemble-cap") eo.cap = std::atof(next().c_str());
    else if (a == "--ensemble-oneshot") eo.oneshot = true;
    else if (a == "--theorem-pass") thm = true;
    else if (a == "--logs") logs = next();
    else if (!a.empty() && a[0] == '-') { std::fprintf(stderr, "lbp: unknown argument %s (lbp --help)\n", a.c_str()); return 2; }
    else if (csp.empty()) csp = a;
    else { std::fprintf(stderr, "lbp: more than one instance (%s, %s)\n", csp.c_str(), a.c_str()); return 2; }
  }
  if (header) { std::printf("%s%s%s\n", kBpHeader, pfHeader().c_str(), t21Header().c_str()); return 0; }
  if (csp.empty()) { usage(stderr); return 2; }
  if (const char *e = std::getenv("LBP_LOG")) o.log = std::max(o.log, std::atoi(e));
  bool presetSet = false;
  for (const auto &kv : sets) presetSet |= kv.rfind("preset=", 0) == 0;
  if (preset.empty() && !presetSet) preset = "default";
  if (!preset.empty() && preset != "none") sets.insert(sets.begin(), "preset=" + preset);
  if (preset.empty()) for (const auto &kv : sets) if (kv.rfind("preset=", 0) == 0) preset = kv.substr(7);
  if (label.empty()) label = preset.empty() ? "none" : preset;
  if (!certDir.empty()) {
    if (!mkdirs(certDir)) { std::fprintf(stderr, "lbp: cannot create %s\n", certDir.c_str()); return 2; }
    sets.push_back("xred_log=" + certDir);
  }
  KnownOptima K;
  std::string err;
  K.load(knownPath.empty() ? defaultKnownOptimaPath() : knownPath, &err);
  Instance in;
  if (!loadInstance(csp, in, &err, &K)) return std::fprintf(stderr, "%s\n", err.c_str()), 1;
  for (const auto &kv : sets) {
    const size_t eq = kv.find('=');
    if (eq == std::string::npos || !o.set(kv.substr(0, eq), kv.substr(eq + 1))) return std::fprintf(stderr, "bad --set %s\n", kv.c_str()), 2;
    if (kv.substr(0, eq) != "preset") o.user_keys.insert(kv.substr(0, eq));
  }
  o.threads = o.deterministic ? 1 : std::max(1, threads);
  o.nodes_csv = nodesCsv;
  if (!logs.empty()) {
    if (o.root_iters_csv.empty()) o.root_iters_csv = logs + ".root_iters.csv";
    if (o.cuts_csv.empty()) o.cuts_csv = logs + ".cuts.csv";
    if (o.events_csv.empty()) o.events_csv = logs + ".events.csv";
  }
  FILE *out = nullptr;
  bool rowToStdout = csvPath == "-";
  if (rowToStdout) out = stdout;
  else if (!csvPath.empty()) {
    struct stat st;
    const bool fresh = stat(csvPath.c_str(), &st) != 0 || st.st_size == 0;
    out = std::fopen(csvPath.c_str(), "a");
    if (!out) return std::fprintf(stderr, "lbp: cannot write %s\n", csvPath.c_str()), 2;
    if (fresh) std::fprintf(out, "%s%s%s\n", kBpHeader, pfHeader().c_str(), t21Header().c_str());
  } else {
    out = std::fopen("/dev/null", "w");
  }
  ThreadConfig tc = threadConfigForTotal(o.threads);
  tc.deterministic = o.deterministic;
  applyOpenMP(tc);
  bp::BpResult R = bp::solve(in, o);
  const bool solved = R.status == "optimal";
  // the post-solve passes (own time columns, not in time_s)
  if (ens) { eo.seed = o.cg.seed; bp::ensemblePass(in, R, eo); }
  if (thm) bp::theoremPass(in, R, 30);
  // a solved instance must match the known optimum, and no bound may exceed it (stop-the-world bug)
  int mismatch = 0;
  if (in.opt > 0 && ((solved && R.ub != in.opt) || R.lb > in.opt || (R.ub > 0 && R.ub < in.opt))) mismatch = 1;
  if (!R.solution_valid && R.ub > 0) mismatch = 2;
  // open instances — a result outside BPPLIB's best bounds (4) or a proof contradicting the generator's expected
  // optimum (5: solved with UB != expected, or LB above it)
  if (!mismatch && in.opt <= 0) {
    if ((in.best_ub > 0 && R.lb > in.best_ub) || (in.best_lb > 0 && R.ub > 0 && R.ub < in.best_lb)) mismatch = 4;
    else if (in.opt_expected > 0 && ((solved && R.ub != in.opt_expected) || R.lb > in.opt_expected)) mismatch = 5;
  }
  if (mismatch)
    std::fprintf(stderr, "MISMATCH %s: status %s ub %lld lb %lld known optimum %lld valid %d\n", in.name.c_str(), R.status.c_str(),
                 (long long) R.ub, (long long) R.lb, (long long) in.opt, R.solution_valid ? 1 : 0);
  R.x21["th_cert_chk"] = "1";   // certification rule: no mismatch with the known optimum, no uncertified closure
  R.x21["th_cert_viol"] = mismatch ? "1" : "0";
  R.x21["th_cert_worst"] = std::to_string(mismatch);
  const cg::CgResult &rt = R.root;
  const double fmean = R.polluted_nodes > 0 ? static_cast<double>(R.fknap_calls) / static_cast<double>(R.polluted_nodes) : 0.0;
  const int64_t rootGap = rt.lb > 0 && R.ub_root_portfolio > 0 ? R.ub_root_portfolio - std::max<int64_t>(R.lb_root, 0) : -1;
  const bool trivial = std::max(R.init.l1, R.init.l2) >= R.ub_root_portfolio;
  std::fprintf(out, "%s,\"%s\",%zu,%lld,%lld,%s,%lld,%lld,%d,%.4f,%ld,%ld,%ld,%ld,%ld,%ld,%lld,%ld,%ld,%lld,%lld,%ld,%.3f,%ld,%d,%d,%s,",
              in.name.c_str(), in.cls.c_str(), in.n(), (long long) in.c, (long long) in.nMax(),
              in.opt > 0 ? std::to_string(in.opt).c_str() : "", (long long) R.ub, (long long) R.lb, solved ? 1 : 0, R.time, R.nodes,
              R.polluted_nodes, R.pair_branches, R.column_branches, R.dives, R.cover_improvements, (long long) rootGap,
              R.cg_iters_total, R.cols_total, R.dp_passes, R.certificates, R.fknap_calls, fmean, R.fknap_max_node, o.threads,
              o.deterministic ? 1 : 0, label.c_str());
  std::fprintf(out, "%s,%d,%lld,%lld,%lld,%lld,%lld,%.10f,%lld,%d,%s,%s,%ld,%ld,%ld,%.4f,%.4f,%.4f,%.4f,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,"
              "%ld,%ld,%ld,%zu,%d,%d",
              R.status.c_str(), mismatch, (long long) in.totalDemand(), (long long) R.init.l1, (long long) R.init.l2,
              (long long) R.ub_root_portfolio, (long long) R.lb_root, rt.z_rmp, (long long) R.ub_root, R.root_closed ? 1 : 0,
              R.root_closed_by.c_str(), rt.status.c_str(), rt.iters, rt.cols_added, rt.exact_calls, R.t_root, R.init.t_portfolio,
              R.t_primal, R.t_tree_cg, R.integral_nodes, R.pruned_nodes, R.max_depth, R.dive_nodes, R.dive_prunes_budget,
              R.dive_prunes_slack, R.dive_improvements, R.cover_calls, R.cover_mip, R.cover_greedy, R.items_fixed, R.cols_fixed,
              R.warm_starts, R.cold_starts, R.exact_calls_total, R.pool_size, R.solution_valid ? 1 : 0, trivial ? 1 : 0);
  std::fprintf(out, ",%ld,%ld,%ld,%ld,%s", R.primal_skipped, R.primal_iters, R.tree_iters, R.pair_capped, o.cg.lp.c_str());
  std::fprintf(out, ",%s,%s,%s,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%.4f,%.4f,%.4f,%s,%.6g,%ld,%.4f,%.4f,%ld,%ld,%.1f", o.cover_lp.c_str(),
              o.cg.early_node.c_str(), o.cg.portfolio.c_str(), R.count_branches, R.enum_calls, R.enum_closed, R.enum_capped,
              R.enum_ip_limit, R.enum_improvements, R.enum_max, R.t_enum, R.t_cover, R.t_dives,
              R.enum_root_verdict.empty() ? "-" : R.enum_root_verdict.c_str(), R.enum_root_beta, R.enum_root_size, R.enum_root_t_kernel,
              R.enum_root_t_ip, R.max_queue, R.rebuilt_nodes, peakRssMb());
  std::fprintf(out, ",%ld,%s,%d,%d", R.enum_cache_hits, o.cover_mode.c_str(), o.count_branching ? 1 : 0, o.finish == "list" ? 1 : 0);
  std::fprintf(out, ",%ld,%d,%lld,%.4f", R.lp_infeasible_nodes, R.slack_auto, (long long) R.slack_auto_sigma, R.t_root_full);
  std::fprintf(out, ",%s,%ld,%ld,%ld,%ld,%ld,%ld,%lld,%.4f,%.4f,%s,%lld,%lld,%lld,%lld,%.4f,%.4f", o.finish.c_str(), R.gf_calls, R.gf_closed, R.gf_capped,
              R.gf_ip_limit, R.gf_ip_size, R.gf_improvements, (long long) R.gf_max_arcs, R.t_gf_graph, R.t_gf_ip,
              R.gf_root_verdict.empty() ? "-" : R.gf_root_verdict.c_str(), (long long) R.gf_root_sigma, (long long) R.gf_root_arcs,
              (long long) R.gf_root_vertices, (long long) R.gf_root_carcs, R.gf_root_t_graph, R.gf_root_t_ip);
  std::fprintf(out, ",%s,%s,%s,%.9f,%ld,%ld,%.4f", R.gf_root_sizes.empty() ? "-" : R.gf_root_sizes.c_str(),
              R.gf_node_root_sizes.empty() ? "-" : R.gf_node_root_sizes.c_str(), R.gf_cuts_status.empty() ? "-" : R.gf_cuts_status.c_str(),
              R.gf_cuts_lb, R.gf_cuts_added, R.gf_cuts_rounds, R.t_gf_cuts);
  std::fprintf(out, ",%ld,%ld,%.4f", R.cut_nodes, R.cut_node_proofs, R.t_cut_nodes);
  std::fprintf(out, ",%d,%.3g,%s,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%.4f,%.4f,%.4f,%.4f", o.fix ? 1 : 0, o.fix_eps, o.fix_weights.c_str(),
              R.fix_calls, R.fix_closed_empty, R.fix_closed_coverage, R.fix_closed_lp, R.fix_ip_infeasible, R.fix_ip_optimal, R.fix_ip_packing,
              R.fix_ip_limit, R.fix_too_large, R.fix_infeasible_dual, R.fix_errors, R.fix_rounds_total, R.t_fix_lp, R.t_fix_graph, R.t_fix_arclp,
              R.t_fix_ip);
  std::fprintf(out, ",%s,%d,%lld,%lld,%.4f,%.4f,%.4f,%.4f", R.fix_root_verdict.empty() ? "-" : R.fix_root_verdict.c_str(), R.fix_root_rounds,
              (long long) R.fix_root_arcs_members, (long long) R.fix_root_arcs_final, R.fix_root_t_lp, R.fix_root_t_graph, R.fix_root_t_arclp,
              R.fix_root_t_ip);
  std::fprintf(out, ",%d,%d,%s,%g,%g,%s,%ld,%ld,%ld,%ld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%lld,%lld,%lld,%lld", o.fix_nodes ? 1 : 0,
              o.cert_sigma0 ? 1 : 0, o.search.c_str(), o.slice, o.root_share, R.alt_end.empty() ? "-" : R.alt_end.c_str(), R.alt_slices_primal,
              R.alt_slices_proof, R.alt_units_primal, R.alt_units_proof, R.t_alt, R.t_alt_primal, R.t_alt_proof, R.t_root_cuts, R.t_root_build,
              R.t_root_fix, R.t_root_ip, R.t_root_dives, (long long) R.g_arcs_full, (long long) R.g_arcs_sigma, (long long) R.g_arcs_members,
              (long long) R.g_arcs_final);
  const double pc = R.price_g_calls > 0 ? static_cast<double>(R.price_g_calls) : 1.0;
  std::fprintf(out, ",%s,%s,%d,%s,%ld,%ld,%.9f,%.4f,%ld,%ld,%lld,%.4f,%ld,%ld,%lld,%.4f,%ld,%ld,%ld,%ld,%.4f,%ld,%ld,%lld,%ld,%ld,%lld,%.4f,%lld,%.4f",
              o.space.c_str(), o.fixlp.c_str(), o.arc_tests, o.cuts.c_str(), R.g_lp_solves, R.g_lp_iters, R.g_lp_z, R.t_g_lp, R.g_fix_rounds,
              R.g_fix_infeasible, (long long) R.g_fix_removed, R.t_g_fix, R.g_arc_tested, R.g_arc_removed, (long long) R.g_arc_removed_arcs, R.t_g_arc,
              R.dfs_nodes, R.dfs_max_depth, R.dfs_backtracks, R.dfs_restarts, R.t_dfs, R.node_gfix, R.node_gfix_closed, (long long) R.node_gfix_removed,
              R.node_gip, R.node_gip_closed, R.price_g_calls, R.t_price_g, R.price_k_calls, R.t_price_k);
  double cpu = 0;   // CPU time of this process and its forked IP children
  for (int who : {RUSAGE_SELF, RUSAGE_CHILDREN}) {
    struct rusage ru;
    getrusage(who, &ru);
    cpu += static_cast<double>(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) + 1e-6 * static_cast<double>(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
  }
  std::fprintf(out, ",%d,%.3f,%.3f,%d,%lld,%lld,%ld,%s,%.3f,%s,%ld,%ld,%ld,%.9f,%.9f,%.4f,%ld,%ld,%ld,%.4f", R.g_max_cutwidth, R.g_sum_cutwidth / pc,
              R.g_sum_mean_cutwidth / pc, R.g_max_bits, R.g_bb_nodes, R.g_bb_capped, R.g_lp_safeguard, o.split.c_str(), cpu, R.gc_status.empty() ? "-" : R.gc_status.c_str(), R.gc_rounds,
              R.gc_added, R.gc_active, R.gc_z_first, R.gc_z_last, R.t_gc, R.gc_node_calls, R.gc_node_rounds, R.gc_node_proofs, R.t_gc_nodes);
  std::fprintf(out, ",%lld,%.4f,%lld,%lld", R.dag_calls, R.t_dag, R.g_heur_calls, R.g_heur_hits);
  auto gap = [](double v) { return v < -1e299 ? std::string("") : std::to_string(v); };
  std::fprintf(out, ",%lld,%.4f,%g,%d,%s,%s,%ld,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f", R.cg_iters_gfilter, R.t_price_gfilter, o.cg.space_graph_max,
              o.slice_growth ? 1 : 0, gap(R.diag_zg_root_gap).c_str(), gap(R.diag_last_gap).c_str(), R.diag_frac_arcs, R.diag_node_t_total,
              R.diag_node_t_pricing, R.diag_node_t_lp, R.diag_node_t_fix, R.diag_node_t_cuts, R.diag_node_t_dives);
  std::fprintf(out, ",%lld", R.gfilter_exact);
  std::fprintf(out, ",%s,%lld,%lld,%lld,%lld,%lld,%lld,%s,%lld,%lld,%lld,%lld,%.4f,%s,%lld", R.root_cert.empty() ? "-" : R.root_cert.c_str(), R.cert_packing,
              R.cert_bound, R.cert_farkas, R.cert_integer, R.cert_mip, R.unresolved_nodes, R.unresolved_why.empty() ? "-" : R.unresolved_why.c_str(),
              R.art_left_nodes, R.farkas_calls, R.farkas_certified, R.farkas_cols, R.t_farkas, in.opt_source.empty() ? "-" : in.opt_source.c_str(),
              (long long) in.opt);
  {
    std::string fw;
    for (const auto &kv : R.farkas_reasons) fw += (fw.empty() ? "" : "|") + kv.first + ":" + std::to_string(kv.second);
    std::fprintf(out, ",%s", fw.empty() ? "-" : fw.c_str());
  }
  std::fprintf(out, ",%s,%g,%s,%lld,%s,%.4f,%.4f,%.4f,%ld,%ld,%ld,%ld,%lld,%.4f,%g,%g,%g", R.zg_mode.c_str(), o.proof_gate, R.zg_gate.empty() ? "-" : R.zg_gate.c_str(),
              (long long) R.zg_gate_arcs, R.zg_end.empty() ? "-" : R.zg_end.c_str(), R.slice_overrun_max, R.t_zg_tree, R.t_zg_proof, R.zg_slices_tree,
              R.zg_slices_proof, R.zg_units_proof, R.zg_preempted, (long long) R.zg_switch_arcs, R.zg_switch_t, o.slice0, o.slice_cap, o.cg.farkas_time);
  std::fprintf(out, ",%s,%s,%s,%ld,%ld,%ld,%ld,%.4f,%lld,%ld,%.4f,%d,%.4f", o.preset.c_str(), R.preset_branch.empty() ? "-" : R.preset_branch.c_str(),
              R.preset_gip_used.c_str(), R.gcheck_calls, R.gcheck_infeasible, R.gcheck_feasible, R.gcheck_limit, R.t_gcheck, R.cert_gcheck, R.gip_dumps,
              R.tree_overrun_max, R.zg_worker2, R.t_zg_worker2);
  std::fprintf(out, ",%s,%lld,%lld", o.cg.node_stop.c_str(), R.target_stops, R.target_requeued);
  std::fprintf(out, ",%s,%s,%lld,%lld,%lld,%.1f,%.4f,%d,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%.4f", o.node_pricer.c_str(), R.sg_status.c_str(), (long long) R.sg_item_arcs,
              (long long) R.sg_arcs, (long long) R.sg_vertices, R.sg_mb, R.t_sg_build, o.node_probe ? 1 : 0, R.probe_nodes, R.probe_prunable,
              R.probe_below, R.probe_converged, R.probe_iters_cap, R.probe_time_cap, R.probe_other, R.t_probe);
  std::fprintf(out, ",%ld,%ld,%.4f,%ld,%.6f,%ld,%ld,%ld,%.4f,%.1f", R.sg_nodes, R.sg_compacted, R.t_sg_filter, R.mask_calls,
              R.mask_calls > 0 ? R.mask_share_sum / static_cast<double>(R.mask_calls) : -1.0, R.mask_closed, R.mask_evicted, R.mask_dropped, R.t_mask,
              R.mask_peak_mb);
  std::fprintf(out, ",%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%.4f", R.dec_nodes, R.dec_pruned, R.dec_target, R.dec_safeguard, R.dec_resolution, R.dec_other,
              R.cert52_calls, R.cert52_cols, R.t_cert52);
  std::fprintf(out, ",%.4g,%.4g,%ld,%ld,%ld,%ld,%.4f,%.4f,%lld,%lld", R.pricer_tarc, R.pricer_tcell, R.auto_sigma_nodes, R.auto_window_nodes, R.auto_dive_sigma,
              R.auto_dive_window, R.t_dive_sigma, R.t_dive_window, R.win_dp_runs, R.win_calls);
  std::fprintf(out, ",%d,%s,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld", o.cg.prec_mode ? 1 : 0, o.safeguard.c_str(), R.prec_nodes, R.prec_pruned, R.prec_target,
              R.prec_safeguard, R.prec_resolution, R.prec_other, R.prec_iters, R.prec_lp, R.dec_sg_stall, R.dec_sg_tight, R.dec_sg_time);
  std::fprintf(out, ",%ld,%ld,%ld,%lld,%lld,%lld,%lld,%lld,%d,%.3f,%.4f,%.4f,%.4f", R.split_tree_nodes, R.split_dive_nodes, R.split_fallback, R.split_calls,
              R.split_enum_nodes, R.split_capped, R.split_bigK, R.split_cols, R.split_maxK,
              R.split_calls > 0 ? R.split_sumK / static_cast<double>(R.split_calls) : -1.0, R.t_split, R.t_split_dp, R.t_split_enum);
  {
    std::string oc;
    for (const auto &kv : R.cut_node_outcomes) oc += (oc.empty() ? "" : "|") + kv.first + ":" + std::to_string(kv.second);
    std::fprintf(out, ",%s,%ld,%ld,%ld,%s,%.6g,%.4f,%d,%ld,%ld,%ld,%ld,%.4f,%ld,%s", o.split_cuts.c_str(), R.cut_root_rounds, R.cut_root_added, R.cut_root_active,
                R.cut_root_status.c_str(), R.cut_root_lift, R.t_cut_root, R.cut_root_proof, R.cut_node_calls, R.cut_node_rounds, R.cut_node_added,
                R.cut_node_prunes, R.t_cut_node, R.cut_max_active, oc.empty() ? "-" : oc.c_str());
  }
  std::fprintf(out, ",%d,%ld,%ld,%d,%.4f,%d,%ld,%ld,%ld,%ld,%.4f,%d,%ld,%d,%ld", o.root_restarts, R.restarts, R.restart_distinct, R.restart_found, R.t_restarts,
              o.residual_exact, R.resid_calls, R.resid_found, R.resid_infeasible, R.resid_limit, R.t_resid, o.dive_nodes_sigma0 ? 1 : 0,
              R.dive_sigma0_skipped, R.pf_sigma0_skip, R.dec_sg_iters);
  std::fprintf(out, ",%ld,%ld,%lld,%lld,%lld,%lld,%.4f", R.closures_capped, R.closures_fallback, R.split_fb_calls, R.split_fb_kdp, R.split_fb_bb,
              R.split_fb_timeout, R.t_split_fb);
  std::fprintf(out, "%s%s\n", pfRow(R.init).c_str(), t21Row(R).c_str());
  std::fflush(out);
  if (out != stdout) std::fclose(out);
  FILE *sm = rowToStdout ? stderr : stdout;
  std::fprintf(sm, "lbp %s, preset %s, time limit %g s, %d thread%s%s\n", LBP_VERSION, preset.empty() ? "none" : preset.c_str(), o.time_limit,
               o.threads, o.threads == 1 ? "" : "s", o.deterministic ? ", deterministic" : "");
  std::fprintf(sm, "instance  %s: %zu item types, %lld items, capacity %lld\n", in.name.c_str(), in.n(), (long long) in.totalDemand(), (long long) in.c);
  std::fprintf(sm, "status    %s\n", R.status.c_str());
  if (solved) std::fprintf(sm, "optimum   %lld bins\n", (long long) R.ub);
  else std::fprintf(sm, "best      %lld bins (lower bound %lld)\n", (long long) R.ub, (long long) R.lb);
  std::fprintf(sm, "bounds    LB %lld, UB %lld (L1 %lld, L2 %lld)\n", (long long) R.lb, (long long) R.ub, (long long) R.init.l1, (long long) R.init.l2);
  std::fprintf(sm, "time      %.3f s\n", R.time);
  std::fprintf(sm, "closure   %s\n", closureText(R, trivial).c_str());
  if (mismatch) std::fprintf(sm, "MISMATCH  with the known optimum %lld (code %d)\n", (long long) in.opt, mismatch);
  if (!certDir.empty()) {
    if (!writeCertificate(certDir, in, R, preset.empty() ? "none" : preset, trivial)) return std::fprintf(stderr, "lbp: cannot write the certificate in %s\n", certDir.c_str()), 2;
    std::fprintf(sm, "certificate %s (check: xcheck %s %s)\n", certDir.c_str(), certDir.c_str(), csp.c_str());
  }
  return mismatch ? 3 : 0;
}
