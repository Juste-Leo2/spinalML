# nextpnr-himbaechel SDC for Tang Primer 20K DDR3 internal PLL clocks.
# sys_clk and optional host_clk are generated dynamically from the board JSON / --clk.
create_clock -name pll_clkoutd -period 13.168 [get_nets ddr3.ddr3.area_bridge.io_pclk]
create_clock -name pll_clkout -period 3.292 [get_nets ddr3.ddr3.area_ctrl.io_fclk]
create_clock -name io_ck -period 6.584 [get_nets ddr3.ddr3.area_ctrl.io_ck]
