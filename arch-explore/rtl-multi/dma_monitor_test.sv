// dma_monitor.sv 的單元測試，由 dma_monitor_test.py 編譯與執行。
// 用假的 RocketTile 提供 monitor 要看的訊號，名稱與階層和產生出來的 Verilog 相同；scratchpad 的 bank 是真的 ScratchpadBank.sv。
// 每個 cycle、每個 tile 的訊號值由 stim.hex 讀入，在 clock 的下降緣改變。
// SRC_BITS 是讀寫編號在 RTL 裡的寬度：N = 256 是 8，N = 128 是 7；monitor 都要能用。
typedef struct packed {
  logic ra_v, ra_r; logic [7:0] ra_src; logic [3:0] ra_size; logic [36:0] ra_addr;
  logic rd_v, rd_r; logic [7:0] rd_src; logic [3:0] rd_size;
  logic wa_v, wa_r; logic [7:0] wa_src; logic [3:0] wa_size; logic [36:0] wa_addr; logic [63:0] wa_mask; logic [511:0] wa_data;
  logic wd_v, wd_r; logic [7:0] wd_src;
  logic [3:0] bank_rv, bank_wv, bank_rr;            // 每個 bank：要讀、寫入、讀出的資料有人收
  logic computing, reading, writing;
} stim_t;

module FakeCore(input stim_t s);
  wire auto_out_a_valid = s.ra_v, auto_out_a_ready = s.ra_r, auto_out_d_valid = s.rd_v, auto_out_d_ready = s.rd_r;
  wire [`SRC_BITS-1:0] auto_out_a_bits_source = `SRC_BITS'(s.ra_src), auto_out_d_bits_source = `SRC_BITS'(s.rd_src);
  wire [3:0] auto_out_a_bits_size = s.ra_size, auto_out_d_bits_size = s.rd_size;
  wire [36:0] auto_out_a_bits_address = s.ra_addr;
endmodule
module FakeTracker(input stim_t s); wire io_busy = s.reading; endmodule
module FakeReader(input stim_t s); FakeCore core(s); FakeTracker xactTracker(s); endmodule
module FakeWriter(input stim_t s);
  wire auto_out_a_valid = s.wa_v, auto_out_a_ready = s.wa_r, auto_out_d_valid = s.wd_v, auto_out_d_ready = s.wd_r, io_busy = s.writing;
  wire [`SRC_BITS-1:0] auto_out_a_bits_source = `SRC_BITS'(s.wa_src), auto_out_d_bits_source = `SRC_BITS'(s.wd_src);
  wire [3:0] auto_out_a_bits_size = s.wa_size;
  wire [36:0] auto_out_a_bits_address = s.wa_addr;
  wire [63:0] auto_out_a_bits_mask = s.wa_mask;
  wire [511:0] auto_out_a_bits_data = s.wa_data;
endmodule
`define BANK(n) ScratchpadBank spad_mems_``n (.clock(clock), .reset(reset), .io_read_req_valid(s.bank_rv[n]), .io_read_resp_ready(s.bank_rr[n]), .io_write_valid(s.bank_wv[n]));
module FakeSpad(input clock, input reset, input stim_t s);
  FakeReader reader(s); FakeWriter writer(s);
  `BANK(0) `BANK(1) `BANK(2) `BANK(3)
endmodule
module FakeEx(input stim_t s); wire matmul_in_progress = s.computing; endmodule
module FakeGemmini(input clock, input reset, input stim_t s); FakeSpad spad(clock, reset, s); FakeEx ex_controller(s); endmodule
module RocketTile(input clock, input reset, input [1:0] auto_hartid_in, input stim_t s); FakeGemmini gemmini(clock, reset, s); endmodule

module monitor_test;
  localparam TILES = 2, RESET_CYCLES = 8;
  logic [TILES*$bits(stim_t)-1:0] stim [0:`CYCLES-1];
  stim_t [TILES-1:0] now;
  bit clock = 0, reset = 1; int t = 0; string path;
  initial begin void'($value$plusargs("stim=%s", path)); $readmemh(path, stim); now = stim[0]; end
  always #5 clock = !clock;
  always @(negedge clock) begin
    t = t + 1; reset = t < RESET_CYCLES;
    if (t == `CYCLES) $finish; else now = stim[t];
  end
  for (genvar i = 0; i < TILES; i++) begin : tile RocketTile dut(clock, reset, 2'(i + 1), now[i]); end    // hart 編號用 1、2，寫死成 0 會被抓到
endmodule
