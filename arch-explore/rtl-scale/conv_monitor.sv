// 卷積量測用的 monitor：只看訊號，不改變 RTL 行為。
//   1. 鏡射 accumulator SRAM 的每一次寫入（兩個 bank 的 write port，含 byte mask），量測區間結束時整份寫到 +accdump=<檔名>，
//      由 conv_run.py 在 host 端逐元素比對。不必經過 mvout 與 CPU 比對，128x128 才跑得完；程式也用 CPU 比對過，見 conv_functional.csv。
//   2. 印一行 CONV：
//        loop_to_lastacc  LoopConv 開始執行的指令（funct 15）送進 Gemmini，到最後一次寫 accumulator，頭尾都算
//        req_to_lastacc   陣列接受第一個要求（第一塊 weight 開始送進陣列）到最後一次寫 accumulator，頭尾都算
//        computes         execute controller 收到的 compute 指令數，必須等於手算的運算指令數
//        reqs             送進陣列的要求數，至少是 computes + 1（第一塊 weight 單獨送一次）；下一個指令來不及送到時會更多，陣列也會多等，只供找原因
//        tagq_full        MeshWithDelays 的 tag queue 滿了的 cycles；很多就表示陣列在等前面的指令算完
// 區間由 counter 指令開始（counter_reset）與結束（下一個 counter 指令），和 ../onnxim/rtl_monitor/ae_monitor.sv 相同。
// 編譯時用 -DAE_DIM=<陣列邊長> -DAE_ACC_BANK_ROWS=<每個 accumulator bank 的列數>。
module conv_mon #(parameter D = `AE_DIM, ROWS = `AE_ACC_BANK_ROWS, AW = $clog2(ROWS)) (
  input clock, input reset, input cmd_fire, input [6:0] funct, input [63:0] rs1, input ex_fire, input [6:0] ex_funct, input req_fire, input tagq_ready,
  input w0, input [AW-1:0] a0, input [D*32-1:0] d0, input [D*4-1:0] m0,
  input w1, input [AW-1:0] a1, input [D*32-1:0] d1, input [D*4-1:0] m1);
  reg [D*32-1:0] bank0 [0:ROWS-1], bank1 [0:ROWS-1];
  wire [D*32-1:0] b0, b1;
  genvar g;
  generate for (g = 0; g < D * 4; g = g + 1) begin : mask
    assign b0[8*g+:8] = {8{m0[g]}};
    assign b1[8*g+:8] = {8{m1[g]}};
  end endgenerate
  longint unsigned cyc = 0, t_loop, t_req, t_acc;
  int computes, reqs, full, fd; reg open = 0;
  string path;
  always @(posedge clock) begin
    cyc <= cyc + 1;
    if (w0) bank0[a0] <= (bank0[a0] & ~b0) | (d0 & b0);
    if (w1) bank1[a1] <= (bank1[a1] & ~b1) | (d1 & b1);
    if (reset) open <= 0;
    else begin
      if (open) begin
        if (cmd_fire && funct == 15) t_loop <= cyc;
        if (ex_fire && (ex_funct == 4 || ex_funct == 5)) computes <= computes + 1;
        if (req_fire) begin if (reqs == 0) t_req <= cyc; reqs <= reqs + 1; end
        if (w0 || w1) t_acc <= cyc;
        if (!tagq_ready) full <= full + 1;
      end
      if (cmd_fire && funct == 7'd126) begin
        if (rs1[0]) begin open <= 1; computes <= 0; reqs <= 0; full <= 0; t_loop <= cyc; t_req <= cyc; t_acc <= cyc; end
        else if (open) begin
          open <= 0;
          $display("CONV loop_to_lastacc=%0d req_to_lastacc=%0d computes=%0d reqs=%0d tagq_full=%0d", t_acc - t_loop + 1, t_acc - t_req + 1, computes, reqs, full);
          if ($value$plusargs("accdump=%s", path)) begin
            fd = $fopen(path, "w");
            for (int r = 0; r < ROWS; r++) $fwrite(fd, "%h\n", bank0[r]);
            for (int r = 0; r < ROWS; r++) $fwrite(fd, "%h\n", bank1[r]);
            $fclose(fd);
          end
        end
      end
    end
  end
endmodule
bind Gemmini conv_mon conv_mon_i(.clock(clock), .reset(reset),
  .cmd_fire(io_cmd_valid & io_cmd_ready), .funct(io_cmd_bits_inst_funct), .rs1(io_cmd_bits_rs1),
  .ex_fire(ex_controller.io_cmd_valid & ex_controller.io_cmd_ready), .ex_funct(ex_controller.io_cmd_bits_cmd_inst_funct),
  .req_fire(ex_controller.mesh.io_req_valid & ex_controller.mesh.io_req_ready), .tagq_ready(ex_controller.mesh._tagq_io_enq_ready),
  .w0(spad.acc_mems_0.mem.mem.W0_en), .a0(spad.acc_mems_0.mem.mem.W0_addr), .d0(spad.acc_mems_0.mem.mem.W0_data), .m0(spad.acc_mems_0.mem.mem.W0_mask),
  .w1(spad.acc_mems_1.mem.mem.W0_en), .a1(spad.acc_mems_1.mem.mem.W0_addr), .d1(spad.acc_mems_1.mem.mem.W0_data), .m1(spad.acc_mems_1.mem.mem.W0_mask));
