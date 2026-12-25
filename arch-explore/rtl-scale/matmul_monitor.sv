// 補充 ../onnxim/rtl_monitor/ae_monitor.sv：在同一個量測區間內，記錄陣列開始收 weight 與開始收 A 的時間。只看訊號，不改變行為。
// 每個區間印一行 MSH，時間都從第一個 preload 指令送進 Gemmini 起算（那個 cycle 是 0）：
//   weight_in：陣列接受第一個要求，也就是開始送進第一塊 weight 的時間
//   a_in     ：陣列接受第二個要求，也就是第一塊 weight 送完、開始送 A 的時間
module ae_mesh_mon(input clock, input reset, input cmd_fire, input [6:0] funct, input [63:0] rs1, input req_fire);
  longint unsigned cyc = 0, t_pre, t_req1, t_req2;
  int win = 0, n_req; reg open = 0, pre_seen;
  wire is_cnt = cmd_fire && funct == 7'd126;
  always @(posedge clock) begin
    cyc <= cyc + 1;
    if (reset) open <= 0;
    else begin
      if (open) begin
        if (cmd_fire && funct == 6 && !pre_seen) begin pre_seen <= 1; t_pre <= cyc; end
        if (req_fire) begin
          if (n_req == 0) t_req1 <= cyc;
          if (n_req == 1) t_req2 <= cyc;
          n_req <= n_req + 1;
        end
      end
      if (is_cnt && rs1[0]) begin open <= 1; win <= win + 1; pre_seen <= 0; n_req <= 0; t_pre <= 0; t_req1 <= 0; t_req2 <= 0; end
      else if (is_cnt && open) begin
        open <= 0;
        $display("MSH win=%0d reqs=%0d weight_in=%0d a_in=%0d", win, n_req, t_req1 - t_pre, t_req2 - t_pre);
      end
    end
  end
endmodule
bind Gemmini ae_mesh_mon ae_mesh_mon_i(.clock(clock), .reset(reset),
  .cmd_fire(io_cmd_valid & io_cmd_ready), .funct(io_cmd_bits_inst_funct), .rs1(io_cmd_bits_rs1),
  .req_fire(ex_controller.mesh.io_req_valid & ex_controller.mesh.io_req_ready));
