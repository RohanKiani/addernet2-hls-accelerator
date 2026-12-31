#!/bin/sh
# usage: sh pwr.sh v3   (after run_hls.tcl with cosim and run_vivado.sh)
# Power from switching activity: simulates the routed netlist with the co-simulation testbench on one image,
# records the switching activity of every net (SAIF) and reruns report_power with it.
# Written for Windows (Git Bash). Result: vivado_<version>/impl_power_saif.rpt
VIVADO=${VIVADO:-'C:\Xilinx\Vivado\2019.1'}
VB=$(cygpath -m "$VIVADO")/bin
V=$1; H=$(cd "$(dirname "$0")" && pwd)
S=$H/prj_$V/sol/sim; W=$S/verilog_pwr; WM=$(cygpath -m $W)
rm -rf $W; mkdir -p $W
mkdir -p $S/tv/rtldatafile_cosim; cp -n $S/tv/rtldatafile/* $S/tv/rtldatafile_cosim/ 2>/dev/null
cp $S/verilog/addernet.autotb.v $S/verilog/AESL_*.v $S/verilog/glbl.v $W/

cd $H/vivado_$V
cat > netlist.tcl <<T
open_checkpoint impl.dcp
write_verilog -mode funcsim -force $WM/addernet_netlist.v
set f [open $WM/hier.txt w]
foreach c [get_cells -hier -filter {IS_PRIMITIVE == 0}] { puts \$f \$c }
close \$f
T
cmd //c "$VB/vivado.bat -mode batch -nojournal -source netlist.tcl" > netlist.log 2>&1

# signals are collected per module instance: a recursive get_objects does not finish on this design
cd $W
{ echo 'sv work "glbl.v"'; for f in addernet.autotb.v AESL_*.v; do echo "sv xil_defaultlib \"$f\""; done; echo 'verilog xil_defaultlib "addernet_netlist.v"'; } > pwr.prj
cat > pwr.tcl <<T
open_saif addernet.saif
set top /apatb_addernet_top/AESL_inst_addernet
set objs [get_objects \$top/*]
set f [open hier.txt]
foreach c [split [read \$f] "\n"] { if {\$c ne ""} { set objs [concat \$objs [get_objects -quiet \$top/\$c/*]] } }
close \$f
log_saif \$objs
run all
close_saif
quit
T
cat > run.bat <<T
call $VB/xelab xil_defaultlib.apatb_addernet_top glbl -prj pwr.prj -d POST_SYN -debug typical -L xil_defaultlib -L unisims_ver -L xpm -s pwr
call $VB/xsim pwr -tclbatch pwr.tcl
T
cmd //c ".\run.bat" > sim.log 2>&1

cd $H/vivado_$V
cat > power_saif.tcl <<T
open_checkpoint impl.dcp
read_saif -strip_path apatb_addernet_top/AESL_inst_addernet $WM/addernet.saif
report_power -file impl_power_saif.rpt
T
cmd //c "$VB/vivado.bat -mode batch -nojournal -source power_saif.tcl" > power_saif.log 2>&1
grep -E "Design nets matched" power_saif.log
grep -E "Total On-Chip|Confidence Level  " impl_power_saif.rpt | head -2
cmp $S/tv/rtldatafile/rtl.addernet.autotvout_gmem2.dat $S/tv/rtldatafile_cosim/rtl.addernet.autotvout_gmem2.dat \
    && echo "netlist simulation output equals co-simulation output"
