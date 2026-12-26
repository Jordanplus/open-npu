// 單元測試的頂層：16 個 SimDRAM，參數同 TestHarness.sv。訊號由 mem_tb.cc 驅動。
// 第 i 個實例接第 (5i + 3) % 16 個通道：記憶體模型不可以假設實例的順序就是通道的順序。
module mem_tb (
  input clock, reset,
  input  [15:0] ar_valid, aw_valid, w_valid, w_last, r_ready, b_ready,
  output [15:0] ar_ready, aw_ready, w_ready, r_valid, r_last, b_valid,
  input  [15:0][31:0] ar_addr, ar_id, ar_size, ar_len, aw_addr, aw_id, aw_size, aw_len, w_strb,
  output [15:0][31:0] r_id, b_id,
  input  [15:0][255:0] w_data,
  output [15:0][255:0] r_data
);
  for (genvar i = 0; i < 16; i++) begin : port
    localparam c = (5 * i + 3) % 16;
    wire [1:0] r_resp, b_resp;
    SimDRAM #(.ADDR_BITS(32), .DATA_BITS(256), .ID_BITS(6), .LINE_SIZE(64), .MEM_BASE(32'h80000000), .MEM_SIZE(32'h10000000), .CLOCK_HZ(1000000000)) dram (
      .clock(clock), .reset(reset),
      .axi_ar_valid(ar_valid[c]), .axi_ar_ready(ar_ready[c]), .axi_ar_bits_addr(ar_addr[c]), .axi_ar_bits_id(ar_id[c][5:0]), .axi_ar_bits_size(ar_size[c][2:0]), .axi_ar_bits_len(ar_len[c][7:0]),
      .axi_ar_bits_burst(2'd1), .axi_ar_bits_lock(1'b0), .axi_ar_bits_cache(4'd0), .axi_ar_bits_prot(3'd0), .axi_ar_bits_qos(4'd0),
      .axi_aw_valid(aw_valid[c]), .axi_aw_ready(aw_ready[c]), .axi_aw_bits_addr(aw_addr[c]), .axi_aw_bits_id(aw_id[c][5:0]), .axi_aw_bits_size(aw_size[c][2:0]), .axi_aw_bits_len(aw_len[c][7:0]),
      .axi_aw_bits_burst(2'd1), .axi_aw_bits_lock(1'b0), .axi_aw_bits_cache(4'd0), .axi_aw_bits_prot(3'd0), .axi_aw_bits_qos(4'd0),
      .axi_w_valid(w_valid[c]), .axi_w_ready(w_ready[c]), .axi_w_bits_data(w_data[c]), .axi_w_bits_strb(w_strb[c]), .axi_w_bits_last(w_last[c]),
      .axi_r_valid(r_valid[c]), .axi_r_ready(r_ready[c]), .axi_r_bits_id(r_id[c][5:0]), .axi_r_bits_resp(r_resp), .axi_r_bits_data(r_data[c]), .axi_r_bits_last(r_last[c]),
      .axi_b_valid(b_valid[c]), .axi_b_ready(b_ready[c]), .axi_b_bits_id(b_id[c][5:0]), .axi_b_bits_resp(b_resp));
    assign r_id[c][31:6] = 0;
    assign b_id[c][31:6] = 0;
  end
endmodule
