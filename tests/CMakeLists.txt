# Unit and reference tests (ctest). Labels: kernel, core, io, lp, examples, timing; long (only with -DLBP_LONG_TESTS=ON).
# Tests that read BPPLIB instances need them under ${LBP_INSTANCES_DIR}/BPP_Benchmarks (scripts/get_instances.sh); without them those
# tests are registered as disabled (ctest lists them as "Not Run (Disabled)").
if(EXISTS "${LBP_INSTANCES_DIR}/BPP_Benchmarks/ANI_AI_CSP/AI/201_2500_DI_0.txt")
  set(LBP_HAVE_INSTANCES TRUE)
else()
  set(LBP_HAVE_INSTANCES FALSE)
  message(STATUS "lbp: no BPPLIB instances under ${LBP_INSTANCES_DIR}/BPP_Benchmarks: the tests that read them are disabled "
                 "(run scripts/get_instances.sh, then cmake again)")
endif()

# scale of the randomized solver tests (1 = the full development suite, LBP_LONG_TESTS)
set(LBP_TEST_SCALE_BP 0.25 CACHE STRING "test_bp scale")
set(LBP_TEST_SCALE_GRAPH 0.1 CACHE STRING "test_graph scale")
set(LBP_TEST_SCALE_ENGINE 0.25 CACHE STRING "test_engine scale")
set(LBP_TEST_SCALE_REDUCTIONS 0.25 CACHE STRING "test_reductions scale")

function(lbp_needs_instances)
  if(NOT LBP_HAVE_INSTANCES)
    set_tests_properties(${ARGN} PROPERTIES DISABLED TRUE)
  endif()
endfunction()

function(lbp_test name)
  add_executable(${name} ${name}.cpp)
  target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic)
  target_compile_definitions(${name} PRIVATE LBP_BENCH_DIR="${LBP_INSTANCES_DIR}" LBP_REPO_DIR="${PROJECT_SOURCE_DIR}"
    LBP_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
  target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  target_link_libraries(${name} PRIVATE lbp_core)
endfunction()

# ---------------------------------------------------------------- io, threads, LP backend
lbp_test(test_io_csp)
lbp_test(test_io_all)
lbp_test(test_threads)
lbp_test(test_kernel_libs)
lbp_test(test_lp_probe)
lbp_test(test_lp_backend)
add_test(NAME io_csp COMMAND test_io_csp)
add_test(NAME io_all_instances COMMAND test_io_all)
add_test(NAME threads COMMAND test_threads)
add_test(NAME kernel_libs COMMAND test_kernel_libs)
add_test(NAME lp_highs COMMAND test_lp_probe highs)
add_test(NAME lp_backend COMMAND test_lp_backend)
set_tests_properties(io_csp io_all_instances PROPERTIES LABELS io TIMEOUT 600)
set_tests_properties(threads PROPERTIES LABELS core ENVIRONMENT OMP_NUM_THREADS=3)
set_tests_properties(kernel_libs PROPERTIES LABELS core)
set_tests_properties(lp_highs lp_backend PROPERTIES LABELS lp TIMEOUT 300)
lbp_needs_instances(io_csp io_all_instances)

# ---------------------------------------------------------------- kernels: each test compiled for both kernel configurations
add_library(ks_ref STATIC ref/ref_knap.c)
target_include_directories(ks_ref PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/ref)
target_compile_options(ks_ref PRIVATE -Wall -Wextra -Werror)

# lbp_kernel_test(<name> <random instances, LBP_TEST_N> <needs instances>)
function(lbp_kernel_test name n inst)
  foreach(cfg small large)
    string(TOUPPER ${cfg} CFG)
    add_executable(${name}_${cfg} ${name}.c)
    target_compile_definitions(${name}_${cfg} PRIVATE KS_${CFG} LBP_BENCH_DIR="${LBP_INSTANCES_DIR}" LBP_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/data")
    target_compile_options(${name}_${cfg} PRIVATE -Wall -Wextra -Werror)
    target_link_libraries(${name}_${cfg} PRIVATE ks_${cfg} ks_ref m)
    add_test(NAME ${name}_${cfg} COMMAND ${name}_${cfg})
    set_tests_properties(${name}_${cfg} PROPERTIES LABELS kernel TIMEOUT 1800 ENVIRONMENT LBP_TEST_N=${n})
    if(inst)
      lbp_needs_instances(${name}_${cfg})
    endif()
  endforeach()
endfunction()

lbp_kernel_test(test_combo 2000 FALSE)
lbp_kernel_test(test_bouknap 1000 TRUE)
lbp_kernel_test(test_ssknap 12000 FALSE)
lbp_kernel_test(test_fknap 20000 TRUE)
lbp_kernel_test(test_gibbsknap 2000 FALSE)
lbp_kernel_test(test_enumknap 12000 FALSE)
lbp_kernel_test(test_graphknap 12000 FALSE)

# ---------------------------------------------------------------- the solver
lbp_test(test_lehmer)
lbp_test(test_heuristics)
lbp_test(test_entropic)
lbp_test(test_colgen)
lbp_test(test_bounds)
lbp_test(test_bp)
lbp_test(test_graph)
lbp_test(test_engine)       # k-best pricing, the perfect-packing re-cover, cut separation, the switches in the solver
lbp_test(test_reductions)   # the exchange reductions and the search against brute force, the independent checker, the solver
lbp_test(test_backdoor)     # backdoor peeling: the conditional-exchange lemma against brute force, the reference decisions, the solver
lbp_test(test_certification)   # v1.0.1: child centres by row identity, bounds only at sign-correct multipliers (minimal example, brute
                               # force), graph-IP verdicts confirmed by gcheck, the tools' closures gated by the independent checker

add_test(NAME lehmer COMMAND test_lehmer)
add_test(NAME heuristics COMMAND test_heuristics)
add_test(NAME entropic COMMAND test_entropic)
add_test(NAME colgen COMMAND test_colgen)
add_test(NAME bounds COMMAND test_bounds)
add_test(NAME graph COMMAND test_graph ${LBP_TEST_SCALE_GRAPH})
add_test(NAME backdoor COMMAND test_backdoor)
set(LBP_SOLVER_TESTS lehmer heuristics entropic colgen bounds graph backdoor)
# the branch-and-price suite, the engine's switches and the reductions, one ctest entry per part (they run in parallel)
foreach(part pricer nodelp tiny determinism enum graph fix fork cuts time farkas noise target probe sigma auto prec split cover cuts20
             root-cut-loop below rcfix itemprune dagcheck)
  add_test(NAME bp.${part} COMMAND ${CMAKE_COMMAND} -E env TEST_BP_ONLY=${part} $<TARGET_FILE:test_bp> ${LBP_TEST_SCALE_BP})
  list(APPEND LBP_SOLVER_TESTS bp.${part})
endforeach()
foreach(part kbest split cover l106 pps p107 sep solve interleave iltimeout)
  add_test(NAME engine.${part} COMMAND ${CMAKE_COMMAND} -E env TEST22_ONLY=${part} $<TARGET_FILE:test_engine> ${LBP_TEST_SCALE_ENGINE})
  list(APPEND LBP_SOLVER_TESTS engine.${part})
endforeach()
foreach(part rules generator xonly deep negcount reducedpost slices)
  add_test(NAME reductions.${part} COMMAND ${CMAKE_COMMAND} -E env TEST23_ONLY=${part} $<TARGET_FILE:test_reductions> ${LBP_TEST_SCALE_REDUCTIONS})
  list(APPEND LBP_SOLVER_TESTS reductions.${part})
endforeach()
foreach(part centre minimal random gip xgate)
  add_test(NAME certification.${part} COMMAND ${CMAKE_COMMAND} -E env TEST28_ONLY=${part} $<TARGET_FILE:test_certification>)
  list(APPEND LBP_SOLVER_TESTS certification.${part})
endforeach()
# the solver part asserts that every path of the solver was exercised: the full number of runs
add_test(NAME reductions.solve COMMAND ${CMAKE_COMMAND} -E env TEST23_ONLY=solve $<TARGET_FILE:test_reductions> 1)
list(APPEND LBP_SOLVER_TESTS reductions.solve)
set_tests_properties(${LBP_SOLVER_TESTS} PROPERTIES LABELS core TIMEOUT 3600)
# a wall-clock check (the solver stops within 5 s of a 20 s limit): run alone
set_tests_properties(bp.time PROPERTIES RUN_SERIAL TRUE)
# tests whose verdict depends on wall-clock budgets (the time limit, the search's time caps): they can fail on a loaded machine;
# label timing (skip them with ctest -LE timing)
set_tests_properties(bp.time reductions.generator reductions.deep reductions.slices PROPERTIES LABELS "core;timing")
list(REMOVE_ITEM LBP_SOLVER_TESTS lehmer colgen)
lbp_needs_instances(${LBP_SOLVER_TESTS})

if(LBP_LONG_TESTS)
  add_test(NAME graph_regress_1002 COMMAND ${CMAKE_COMMAND} -E env TEST_GRAPH_ONLY=regress1002 $<TARGET_FILE:test_graph>)
  add_test(NAME graph_regress_16f COMMAND ${CMAKE_COMMAND} -E env TEST_GRAPH_ONLY=regress16f $<TARGET_FILE:test_graph>)
  add_test(NAME graph_slices COMMAND ${CMAKE_COMMAND} -E env TEST_GRAPH_ONLY=slices $<TARGET_FILE:test_graph>)
  add_test(NAME bp_full COMMAND test_bp 1)
  add_test(NAME graph_full COMMAND test_graph 1)
  add_test(NAME engine_full COMMAND test_engine 1)
  add_test(NAME reductions_full COMMAND test_reductions 1)
  set_tests_properties(graph_regress_1002 graph_regress_16f graph_slices bp_full graph_full engine_full reductions_full PROPERTIES
    LABELS long TIMEOUT 14400)
  lbp_needs_instances(graph_regress_1002 graph_regress_16f graph_slices bp_full graph_full engine_full reductions_full)
endif()

# ---------------------------------------------------------------- the examples: lbp and xcheck on examples/, compared with the expected output
foreach(ex example1 example2 example3)
  add_test(NAME example_${ex}
    COMMAND ${CMAKE_COMMAND} -DLBP=$<TARGET_FILE:lbp> -DXCHECK=$<TARGET_FILE:xcheck> -DEXAMPLE=${PROJECT_SOURCE_DIR}/examples/${ex}.txt
            -DEXPECTED=${PROJECT_SOURCE_DIR}/examples/${ex}.expected -DWORK=${CMAKE_CURRENT_BINARY_DIR}/examples/${ex}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/run_example.cmake)
  set_tests_properties(example_${ex} PROPERTIES LABELS examples TIMEOUT 600)
endforeach()
