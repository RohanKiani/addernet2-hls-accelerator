# Out-of-context synthesis, place and route of the HLS RTL at 200 MHz.
# export_design in Vivado HLS 2019.1 fails for dates after 2021, so the generated Verilog is
# implemented directly. Use run_vivado.sh.
set part xczu5ev-sfvc784-2LV-e
read_verilog [glob *.v]
synth_design -top addernet -part $part -mode out_of_context -flatten_hierarchy rebuilt
create_clock -name ap_clk -period 5.000 [get_ports ap_clk]
report_utilization -file synth_util.rpt
opt_design
place_design
phys_opt_design
route_design
report_utilization -file impl_util.rpt
report_utilization -hierarchical -hierarchical_depth 2 -file impl_util_hier.rpt
report_timing_summary -file impl_timing.rpt
set_operating_conditions -design_power_budget 10
set_switching_activity -default_toggle_rate 12.5 -default_static_probability 0.5
report_power -file impl_power.rpt
write_checkpoint -force impl.dcp
