// 接在 P3 的 Gemmini RTL 上的 monitor：只看訊號，不改變 RTL 行為。
// 每個量測區間由 counter 指令開始與結束，印出一行 MON。這裡使用的是 pre_to_lastacc：
// 從第一個 preload 指令送進 Gemmini，到最後一次寫 accumulator，頭尾都算。
package ae_mon_pkg;
  longint unsigned dram_rbeats = 0, dram_wbeats = 0;
endpackage

// Binds into SimDRAM: counts AXI data beats at the DRAM port.
module ae_dram_mon(input clock, input reset, input rv, input rr, input wv, input wr);
  always @(posedge clock) if (!reset) begin
    if (rv && rr) ae_mon_pkg::dram_rbeats <= ae_mon_pkg::dram_rbeats + 1;
    if (wv && wr) ae_mon_pkg::dram_wbeats <= ae_mon_pkg::dram_wbeats + 1;
  end
endmodule

// Binds into Gemmini. A window opens at the counter-reset command and closes at the next counter command.
module ae_gemmini_mon(
  input clock, input reset,
  input cmd_fire, input [6:0] funct, input [63:0] rs1,
  input a_fire, input [2:0] a_op, input [3:0] a_size, input [15:0] a_mask,
  input d_fire, input [2:0] d_op,
  input acc_w0, input acc_w1,
  input ld_busy, input st_busy, input ex_busy, input busy);
  longint unsigned cyc = 0;
  int win = 0; reg open = 0;
  longint unsigned t_first_pre, t_last_cmp, t_last_acc, t_last_busy, r0, w0;
  int n_pre, n_cmp, n_mvin, n_mvout, n_loop, n_get, get_bytes, n_putbeat, put_bytes, n_dbeat, n_acc, ex_only, any_ld, any_st, n_ld_ex, n_all;
  wire is_cnt = cmd_fire && funct == 7'd126;
  always @(posedge clock) begin
    cyc <= cyc + 1;
    if (reset) open <= 0;
    else begin
      if (open) begin
        if (cmd_fire && funct == 6) begin if (n_pre == 0) t_first_pre <= cyc; n_pre <= n_pre + 1; end
        if (cmd_fire && (funct == 4 || funct == 5)) begin t_last_cmp <= cyc; n_cmp <= n_cmp + 1; end
        if (cmd_fire && (funct == 1 || funct == 2 || funct == 14)) n_mvin <= n_mvin + 1;
        if (cmd_fire && funct == 3) n_mvout <= n_mvout + 1;
        if (cmd_fire && funct == 8) n_loop <= n_loop + 1;
        if (a_fire && a_op == 4) begin n_get <= n_get + 1; get_bytes <= get_bytes + (1 << a_size); end
        if (a_fire && a_op <= 1) begin n_putbeat <= n_putbeat + 1; put_bytes <= put_bytes + $countones(a_mask); end
        if (d_fire && d_op == 1) n_dbeat <= n_dbeat + 1;
        if (acc_w0 || acc_w1) begin n_acc <= n_acc + int'(acc_w0) + int'(acc_w1); t_last_acc <= cyc; end
        if (busy) t_last_busy <= cyc;
        if (ex_busy && !ld_busy && !st_busy) ex_only <= ex_only + 1;
        if (ld_busy) any_ld <= any_ld + 1;
        if (st_busy) any_st <= any_st + 1;
        if (ld_busy && ex_busy && !st_busy) n_ld_ex <= n_ld_ex + 1;
        if (ld_busy && ex_busy && st_busy) n_all <= n_all + 1;
      end
      if (is_cnt && rs1[0]) begin
        open <= 1; win <= win + 1;
        t_first_pre <= 0; t_last_cmp <= 0; t_last_acc <= 0; t_last_busy <= 0;
        n_pre <= 0; n_cmp <= 0; n_mvin <= 0; n_mvout <= 0; n_loop <= 0; n_get <= 0; get_bytes <= 0; n_putbeat <= 0; put_bytes <= 0;
        n_dbeat <= 0; n_acc <= 0; ex_only <= 0; any_ld <= 0; any_st <= 0; n_ld_ex <= 0; n_all <= 0;
        r0 <= ae_mon_pkg::dram_rbeats; w0 <= ae_mon_pkg::dram_wbeats;
      end else if (is_cnt && open) begin
        open <= 0;
        $display("MON win=%0d pre=%0d cmp=%0d mvin=%0d mvout=%0d loopws=%0d get=%0d get_bytes=%0d dbeats=%0d putbeats=%0d put_bytes=%0d dram_rd_bytes=%0d dram_wr_bytes=%0d acc_writes=%0d pre_to_lastacc=%0d pre_to_idle=%0d ex_only=%0d ld_ex=%0d ld_st_ex=%0d ld_busy=%0d st_busy=%0d",
          win, n_pre, n_cmp, n_mvin, n_mvout, n_loop, n_get, get_bytes, n_dbeat, n_putbeat, put_bytes,
          (ae_mon_pkg::dram_rbeats - r0) * 8, (ae_mon_pkg::dram_wbeats - w0) * 8, n_acc,
          n_pre > 0 ? t_last_acc - t_first_pre + 1 : 0, n_pre > 0 ? t_last_busy - t_first_pre + 1 : 0, ex_only, n_ld_ex, n_all, any_ld, any_st);
      end
    end
  end
endmodule

bind SimDRAM ae_dram_mon ae_dram_mon_i(.clock(clock), .reset(reset), .rv(axi_r_valid), .rr(axi_r_ready), .wv(axi_w_valid), .wr(axi_w_ready));
bind Gemmini ae_gemmini_mon ae_gemmini_mon_i(.clock(clock), .reset(reset),
  .cmd_fire(io_cmd_valid & io_cmd_ready), .funct(io_cmd_bits_inst_funct), .rs1(io_cmd_bits_rs1),
  .a_fire(auto_spad_id_out_a_valid & auto_spad_id_out_a_ready), .a_op(auto_spad_id_out_a_bits_opcode), .a_size(auto_spad_id_out_a_bits_size), .a_mask(auto_spad_id_out_a_bits_mask),
  .d_fire(auto_spad_id_out_d_valid & auto_spad_id_out_d_ready), .d_op(auto_spad_id_out_d_bits_opcode),
  .acc_w0(spad.acc_mems_0.mem.io_wen), .acc_w1(spad.acc_mems_1.mem.io_wen),
  .ld_busy(_load_controller_io_busy), .st_busy(_store_controller_io_busy), .ex_busy(_ex_controller_io_busy), .busy(io_busy));
