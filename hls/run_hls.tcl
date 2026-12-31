# Vivado HLS 2019.1, run from this folder:
#   vivado_hls -f run_hls.tcl v3
# The version (v1 to v5) can also be set below. Results go to prj_<version>.
# HLS_DATA selects another folder in data/, for example random (see python/random_test.py).

set ver       v3
set data      int6_fbr
set run_csim  1
set run_cosim 1
if {[llength $argv] > 0} { set ver [lindex $argv end] }
if {[info exists ::env(HLS_DATA)]} { set data $::env(HLS_DATA) }

set here  [file normalize [file dirname [info script]]]
set flags "-DQB=6 -DOFW=11 -DFBR=1"

open_project -reset prj_$ver
set_top addernet
add_files $here/src/addernet_$ver.cpp -cflags $flags
add_files -tb $here/src/tb_cosim.cpp -cflags $flags
open_solution -reset sol
set_part xczu5ev-sfvc784-2LV-e
create_clock -period 5 -name default
if {$ver ne "v1"} { set_clock_uncertainty 1.5 }
config_compile -pipeline_loops 0

if {$run_csim} { csim_design -argv "$here/data/$data 1" }
csynth_design
if {$run_cosim} { cosim_design -argv "$here/data/$data 1" -trace_level none }
exit
