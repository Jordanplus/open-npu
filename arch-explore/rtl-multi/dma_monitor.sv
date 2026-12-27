// 每個 Gemmini 一份的 monitor：記錄 DMA 每一筆讀寫、scratchpad 被寫入擋住的讀取、陣列閒置的時間。只看訊號，不改變 RTL 行為。
// 綁在 RocketTile：一個 tile 剛好一份，同一層就有 hart 編號與 gemmini。DMA 訊號取自位址別名解掉之前，才看得出有沒有繞過 L2。
//
// 執行參數：+p5b_out=<前綴> 才會寫檔；另外要有 +p5b_measure 才會寫出 cycle 與 .stall，否則 cycle 欄位都是「-」。
//   <前綴>.rd     收到回覆時一行：<陣列> <發出的 cycle> <位址> <bytes> <收到的 cycle>
//   <前綴>.wr     發出時一行：<陣列> <cycle> <位址> <byte 遮罩> <資料>；收到寫入回覆時一行：<陣列> ack <cycle>
//   <前綴>.stall  每 256 cycles 一行：<陣列> <第幾個區間> <bank 0～3 要讀但被寫入擋住的 cycles> <沒有運算也沒有搬資料的 cycles>。最後一行可能不滿 256
// 位址是完整的 37 bits（bit 36 是 L2 別名）。遮罩與資料是整個 beat，最右邊是「位址去掉最低 6 bits」的那個 byte。
// cycle 由 reset 結束後的第一個 posedge 起算，那時是 0；和 CPU 的 mcycle 只差固定的值。
package p5b_monitor_pkg;                 // 各份 monitor 共用同一組檔案
  int users = 0, fd_rd = 0, fd_wr = 0, fd_stall = 0;
  bit measure = 0;
  function automatic string stamp(longint unsigned c);
    return measure ? $sformatf("%0d", c) : "-";
  endfunction
endpackage

module p5b_monitor import p5b_monitor_pkg::*; (
  input clock, input reset, input [7:0] hart,
  input rd_a_fire, input [7:0] rd_a_source, input [3:0] rd_a_size, input [36:0] rd_a_addr,
  input rd_d_fire, input [7:0] rd_d_source, input [3:0] rd_d_size,
  input wr_a_fire, input [3:0] wr_a_size, input [7:0] wr_a_source, input [36:0] wr_a_addr, input [63:0] wr_a_mask, input [511:0] wr_a_data,
  input wr_d_fire, input [7:0] wr_d_source,
  input [3:0] bank_blocked,              // 每個 bank：這個 cycle 要讀，只因為有寫入而不能讀
  input computing, input reading, input writing);

  longint unsigned cyc = 0, rd_t [256];
  logic [36:0] rd_addr [256];
  logic [3:0] rd_size [256];
  bit [255:0] rd_busy = 0, wr_busy = 0;
  int blocked [4] = '{default: 0}, idle = 0;
  bit on = 0;

  initial begin
    string prefix;
    if ($value$plusargs("p5b_out=%s", prefix)) begin
      on = 1;
      if (users == 0) begin
        measure = $test$plusargs("p5b_measure") != 0;
        fd_rd = $fopen({prefix, ".rd"}, "w");
        fd_wr = $fopen({prefix, ".wr"}, "w");
        if (measure) fd_stall = $fopen({prefix, ".stall"}, "w");
        if (fd_rd == 0 || fd_wr == 0 || (measure && fd_stall == 0)) $fatal(1, "p5b_monitor: cannot open output files");
      end
      users++;
    end
  end

  task automatic write_stall();
    $fwrite(fd_stall, "%0d %0d %0d %0d %0d %0d %0d\n", hart, cyc >> 8, blocked[0], blocked[1], blocked[2], blocked[3], idle);
    blocked = '{default: 0}; idle = 0;
  endtask

  always @(posedge clock) begin
    if (reset) begin cyc = 0; rd_busy = 0; wr_busy = 0; end
    else begin
      if (on) begin
        // 一筆只有一個 beat（匯流排 64 bytes，dma_maxbytes 也是 64），所以一個 fire 就是一整筆。超過 64 bytes 或編號對不起來時，下面的紀錄會是錯的，直接停止
        if (rd_d_fire) begin
          if (!rd_busy[rd_d_source] || rd_d_size != rd_size[rd_d_source]) $fatal(1, "p5b_monitor: read response without matching request");
          rd_busy[rd_d_source] = 0;
          $fwrite(fd_rd, "%0d %s %h %0d %s\n", hart, stamp(rd_t[rd_d_source]), rd_addr[rd_d_source], 1 << rd_size[rd_d_source], stamp(cyc));
        end
        if (rd_a_fire) begin
          if (rd_busy[rd_a_source] || rd_a_size > 6) $fatal(1, "p5b_monitor: read request reuses a busy id or exceeds one beat");
          rd_busy[rd_a_source] = 1; rd_t[rd_a_source] = cyc; rd_addr[rd_a_source] = rd_a_addr; rd_size[rd_a_source] = rd_a_size;
        end
        if (wr_d_fire) begin
          if (!wr_busy[wr_d_source]) $fatal(1, "p5b_monitor: write response without matching request");
          wr_busy[wr_d_source] = 0;
          $fwrite(fd_wr, "%0d ack %s\n", hart, stamp(cyc));
        end
        if (wr_a_fire) begin
          if (wr_busy[wr_a_source] || wr_a_size > 6) $fatal(1, "p5b_monitor: write request reuses a busy id or exceeds one beat");
          wr_busy[wr_a_source] = 1;
          $fwrite(fd_wr, "%0d %s %h %h %h\n", hart, stamp(cyc), wr_a_addr, wr_a_mask, wr_a_data);
        end
        if (measure) begin
          for (int b = 0; b < 4; b++) blocked[b] += int'(bank_blocked[b]);
          idle += int'(!(computing || reading || writing));
          if (cyc[7:0] == 8'hff) write_stall();
        end
      end
      cyc = cyc + 1;
    end
  end

  final if (on) begin
    if (measure && cyc[7:0] != 0) write_stall();
    users--;
    if (users == 0) begin $fclose(fd_rd); $fclose(fd_wr); if (measure) $fclose(fd_stall); end
  end
endmodule

// 「被寫入擋住」＝要讀、沒有 ready、這個 cycle 有寫入，而且讀出的佇列放得下（否則沒有寫入也不能讀）。後半段照抄 Scratchpad.scala 的 q_will_be_empty。
// 雙 port 時 ready 和寫入無關，所以一定是 0。
`define P5B_BANK(n) gemmini.spad.spad_mems_``n
`define P5B_BLOCKED(n) (`P5B_BANK(n).io_read_req_valid & ~`P5B_BANK(n).io_read_req_ready & `P5B_BANK(n).io_write_valid \
  & ({1'b0, `P5B_BANK(n)._q_io_count} + {1'b0, `P5B_BANK(n)._q_io_enq_ready & `P5B_BANK(n).q_io_enq_valid_REG} \
     - {1'b0, `P5B_BANK(n).io_read_resp_ready & `P5B_BANK(n)._q_io_deq_valid} == 2'd0))
// 編號：N = 256 是 8 bits，N = 128 是 7 bits，用 8'() 補 0
bind RocketTile p5b_monitor p5b_monitor_i (.clock(clock), .reset(reset), .hart(8'(auto_hartid_in)),
  .rd_a_fire(gemmini.spad.reader.core.auto_out_a_valid & gemmini.spad.reader.core.auto_out_a_ready),
  .rd_a_source(8'(gemmini.spad.reader.core.auto_out_a_bits_source)), .rd_a_size(gemmini.spad.reader.core.auto_out_a_bits_size),
  .rd_a_addr(gemmini.spad.reader.core.auto_out_a_bits_address),
  .rd_d_fire(gemmini.spad.reader.core.auto_out_d_valid & gemmini.spad.reader.core.auto_out_d_ready),
  .rd_d_source(8'(gemmini.spad.reader.core.auto_out_d_bits_source)), .rd_d_size(gemmini.spad.reader.core.auto_out_d_bits_size),
  .wr_a_fire(gemmini.spad.writer.auto_out_a_valid & gemmini.spad.writer.auto_out_a_ready),
  .wr_a_size(gemmini.spad.writer.auto_out_a_bits_size), .wr_a_source(8'(gemmini.spad.writer.auto_out_a_bits_source)),
  .wr_a_addr(gemmini.spad.writer.auto_out_a_bits_address), .wr_a_mask(gemmini.spad.writer.auto_out_a_bits_mask), .wr_a_data(gemmini.spad.writer.auto_out_a_bits_data),
  .wr_d_fire(gemmini.spad.writer.auto_out_d_valid & gemmini.spad.writer.auto_out_d_ready), .wr_d_source(8'(gemmini.spad.writer.auto_out_d_bits_source)),
  .bank_blocked({`P5B_BLOCKED(3), `P5B_BLOCKED(2), `P5B_BLOCKED(1), `P5B_BLOCKED(0)}),
  // 不能用「tag queue 不是空的」：每次最後一個運算指令會留一筆沒有輸出的紀錄在裡面，要等下一次運算才會被擠出來。這個訊號只看有輸出的指令
  .computing(gemmini.ex_controller.matmul_in_progress),
  .reading(gemmini.spad.reader.xactTracker.io_busy), .writing(gemmini.spad.writer.io_busy));
