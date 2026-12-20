# nextpnr-himbaechel compatible SDC for Tang Primer 20K DDR3 (Ddr3TesterTop / Ddr3UartDemoTop)
create_clock -name sys_clk -period 37.037 [get_ports sys_clk]
create_clock -name host_clk -period 24.691 [get_nets hostPll.io_clkout]
create_clock -name pll_clkoutd -period 13.168 [get_nets ddr3.ddr3.area_bridge.io_pclk]
create_clock -name pll_clkout -period 3.292 [get_nets ddr3.ddr3.area_ctrl.io_fclk]
create_clock -name io_ck -period 6.584 [get_nets ddr3.ddr3.area_ctrl.io_ck]
