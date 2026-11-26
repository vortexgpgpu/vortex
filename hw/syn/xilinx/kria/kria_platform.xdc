# The PS video PLL clock exported to the PL (dp_video_ref_clk). Linux programs
# it per display mode at run time; constrain it at the fastest mode the
# platform supports, 1080p60 = 148.5 MHz.
create_clock -name dp_video_clk -period 6.734 [get_pins -hierarchical -filter {NAME =~ */PS8_i/DPVIDEOREFCLK}]

# The kernel clock (pl_clk0 through the MMCM) and the pixel clock are
# unrelated: the display engine crosses between them through its own
# synchronizers.
set_clock_groups -asynchronous \
  -group [get_clocks -include_generated_clocks clk_pl_0] \
  -group [get_clocks dp_video_clk]
