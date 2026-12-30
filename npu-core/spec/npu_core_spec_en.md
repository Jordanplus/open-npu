<picture><source media="(prefers-color-scheme: dark)" srcset="../brand/arvinsa-logo-reverse.png"><img src="../brand/arvinsa-logo.png" alt="Arvinsa" width="210"></picture>

# npu_core Specification

This version is a translation. If the two versions differ, the Chinese version `npu_core_spec.md` takes precedence.

| Item | Description |
|---|---|
| IP | `npu_core`; the top-level module is `npu_core_top` |
| Version | 1.4, 2026-12-30 |
| Changes | 1.3 to 1.4: added to MATMUL a W4 mode, in which A is signed INT8 and the weights are signed INT4, selected by the new `CMD_PUSH` bit 6, `W4`, and bit 7, `WHI` (Sections 6.4, 8.4, 9.1, and 11.1); with W4 = 0, except that bit 7 can be written and read back, the behavior is the same as in version 1.3. In Section 1.2, rewrote the restriction on mixed types. Added worked example five (Section 11.8), W4 tiling and packing (Section 17.6), and test cases and injected bugs in Chapter 16. 1.2 to 1.3: added to MATMUL an INT4 mode, in which A and the weights are both signed INT4, selected by the new `CMD_PUSH` bit 5, `INT4` (Sections 6.4, 8.4, 9.1, and 11.1); with INT4 = 0, the behavior is the same as in version 1.2. In Section 1.2, added 3 unsupported features. Added worked example four (Section 11.7), INT4 tiling and packing (Section 17.5), and test cases and injected bugs in Chapter 16. Clarified two interpretations: a request is accepted at the rising edge at which the SRAM samples that request (Chapter 10); `exec_state` does not read weights in `IDLE` (Chapter 13). Also defined how timing is aligned when there is a request register in front of the SRAM (Chapter 13). 1.1 to 1.2: added rst3 (Section 5.2), 4 test cases, and 2 injected bugs. 1.0 to 1.1: revised wording; corrected ord4; defined which content is a requirement (Section 1.3); clarified four boundary cases and added cases that were previously not stated; all other hardware behavior is unchanged |
| Function | Integer matrix multiplication C = A × B, where A and B are INT8 or INT4, with INT32 accumulation, and INT8 or INT32 output |
| Parameter | `DIM`, array dimension (number of rows and columns): 4, 16, 64; default 16 |
| Interfaces | APB4 (configuration and commands); AXI-Stream, one input and one output |

## 1 Overview

### 1.1 Features

- Computes C(M×N) = A(M×K) × B(K×N). A and B are both signed INT8 or both signed INT4, or A is signed INT8 and B is signed INT4, selected by each `MATMUL` command. Accumulation uses signed INT32.
- B is the weight matrix. Matrix multiplication is computed by a `DIM` × `DIM` PE array, which is a weight-stationary systolic array: the weights are first preloaded and held in the PEs, and the rows of A are then streamed into the array one by one. Each processing element (PE) performs multiply-accumulate (MAC) operations: one INT8 operation, two INT4 operations, or one INT8 by INT4 operation per cycle.
- Software submits commands over APB. Data enters and leaves through two stream interfaces. There are only three commands: `LOAD`, `MATMUL`, and `STORE`.
- There are two internal memories: the scratchpad holds A and the weights, and the accumulator holds INT32 results.
- The command queue has 12 entries. Execution of the three command types can overlap.
- **Execution semantics:** The result shall equal the result of executing the accepted commands one at a time, in the order of acceptance. Overlapped execution affects timing only and shall not change the result.

### 1.2 Unsupported features

| Not supported | Alternative |
|---|---|
| Bias, input zero point | Software takes the INT32 output and adds the correction itself; the subsequent requantization (conversion from INT32 to INT8) is then also done by software |
| ReLU | Software applies max(y, 0) to the INT8 output. The result is the same as applying ReLU before requantization, because the function in Section 11.3 is monotonically non-decreasing and maps input 0 to output 0 |
| Per-channel scale factors, output zero point | None. The scale factor can only be 2 to the power of −SHIFT, SHIFT = 0 to 31 |
| TFLite-compatible requantization | None. The rounding mode (Section 11.3) and the scale and zero-point support differ from TFLite, so TFLite INT8 models cannot be run directly. When needed, take the INT32 output and perform requantization in software |
| Interrupt | Software polls the `FREE` field of `STATUS` |
| Masking when the output has fewer than `DIM` columns (`tkeep`) | Software sets the unused weight columns to 0 and discards the corresponding output columns after reception |
| Width conversion | When the data source is wider than one beat, external logic splits the data into beats |
| INT4 A with INT8 weights | Software applies sign extension to convert A to INT8 and then uses INT8 mode |
| INT4 output | Software clamps the INT8 output to the range −8 to 7 and then packs two elements into one byte. The result is the same as requantization with direct saturation to INT4, because saturating to INT8 and then clamping to −8 to 7 equals direct clamping |
| Unsigned INT4 | Software stores the values 0 to 15 as INT8 and then uses INT8 mode; when only A is unsigned and the weights are signed INT4, W4 mode can also be used |

### 1.3 Conventions

- Everything in Chapters 3 to 15, except examples and text marked as a NOTE or as a recommendation (should), is a requirement, and every requirement shall be verified. Each exception extends to the end of its list item, paragraph, or table cell; Section 14.3 is explanatory in its entirety. Figures are provided only as a reading aid and add no requirements.
- In Chapters 1 and 2, only the sentences that contain shall or shall not are requirements. These are the execution semantics in Section 1.1 and the top-level name in Section 2.2.
- Chapter 16 specifies requirements for verification, and Chapter 17 is a programming guide; these two chapters place no requirements on the hardware. The appendix contains no requirements.
- When a requirement applies to external logic or software (for example rst1, rst2, and axis7), it is a condition of use to be met by the testbench and software, not a behavior of `npu_core`.
- Matrix dimensions are written in the order M, K, N. Rows and columns are numbered from 0.
- `DIM` is a parameter. Examples use two values, DIM = 16 and DIM = 64.
- x[h:l] denotes bits h down to l of x. Signed numbers are in two's complement.
- INT4 is a signed 4-bit integer with a range of −8 to 7. The expressions INT4 = 0 and INT4 = 1 refer to the `CMD_PUSH` field `INT4` (Section 8.4). With W4 = 0 and INT4 = 0, a MATMUL is said to be in INT8 mode; with W4 = 0 and INT4 = 1, a MATMUL is said to be in INT4 mode.
- With W4 = 1, a MATMUL is said to be in W4 mode: A is INT8, and the weights are INT4. `W4` and `WHI` are also `CMD_PUSH` fields (Section 8.4).
- The low 4 bits of a byte are bits [3:0], and the high 4 bits are bits [7:4].
- `wrap(v, b)`: takes the least significant b bits of v and interprets them as a b-bit signed number.
- Hex digits are uppercase without zero padding, for example `0x1C`.
- The term cycle means a period of `clk_i`. Section 14.1 defines how cycles are counted.
- The term beat means the data transferred by one AXI-Stream handshake (Section 6.3). The term entry means one position in the queue or a buffer. The term issue means to hand a command from the queue to its execution unit (Section 12.1). The term stall means to wait because work cannot continue yet (Chapter 15).
- The term preload means to read weights from the scratchpad and store them in the weight registers of the PEs. This differs from the `LOAD` command: `LOAD` writes data from `s_axis` into the scratchpad.
- Appendix A gives the source of every number; numbers with no measurement or formula behind them are marked as design choices.

## 2 Architecture

### 2.1 Block diagram

![Figure 2-1. Components, showing units and containment only](figures/fig_components.svg)

![Figure 2-2. Top-level block diagram](figures/fig1_top_block_en.svg)

- **LOAD path:** `s_axis` → input buffer → write to the scratchpad.
- **MATMUL path:** scratchpad read of A and weights → PE array → add to the existing accumulator value, or overwrite it.
- **STORE path:** accumulator read → requantization to INT8, or direct output of INT32 → output buffer → `m_axis`.

<!-- page -->

### 2.2 Sub-modules

The module partitioning in the table below is a recommendation. The top-level name shall be `npu_core_top`.

Table 2-1. Modules

| Module | Description | Count |
|---|---|---|
| `npu_core_top` | Top level. Checks that `DIM` is legal | 1 |
| `npu_core_reset_sync` | Reset synchronizer: asynchronous assertion, synchronous deassertion | 1 |
| `npu_core_csr` | APB, 5 registers, command legality check | 1 |
| `npu_core_cmd_queue` | Command queue, 12 entries; dependency check, issue, and release | 1 |
| `npu_core_load_ctrl` | LOAD address counting, input stream control | 1 |
| `npu_core_store_ctrl` | STORE address counting, output stream control | 1 |
| `npu_core_exec_fsm` | State machine of Chapter 13; read addresses for A and the weights | 1 |
| `npu_core_sp_bank` | One scratchpad bank, single-port SRAM (1RW) | 4 |
| `npu_core_pe_array` | Input skew, `DIM` × `DIM` PEs, output deskew | 1 |
| `npu_core_acc_bank` | One accumulator bank, 1R1W SRAM (one read port and one write port) | 2 |
| `npu_core_acc_ctrl` | Accumulator read-modify-write (read, add, write) | 1 |
| `npu_core_requant` | `DIM` lanes, each performing shift, rounding, and saturation | 1 |
| `npu_core_in_buf` | Input buffer, 2 entries | 1 |
| `npu_core_out_buf` | Output buffer; see Section 15.2 for its requirements | 1 |

- The PEs and the requantization lanes are written inside generate loops of their parent modules and are not split into separate modules.
- With DIM = 16, there are 256 PEs and 16 lanes; with DIM = 64, there are 4096 PEs and 64 lanes.
- The number of multiply-accumulate operations that the entire array performs per cycle is as follows: in INT8 mode and W4 mode, DIM × DIM; in INT4 mode, 2 × DIM × DIM. With DIM = 16, these are 256 and 512; with DIM = 64, they are 4096 and 8192.

<!-- page -->

### 2.3 PE array and weight registers

![Figure 2-3. PE array and one PE](figures/fig2_pe_array_en.svg)

- NOTE: A moves from left to right and partial sums move from top to bottom, with each PE adding a delay of 1 cycle; the multiplier pipeline adds a further fixed delay. Column k of A therefore has to be delayed by k cycles before it is fed in (input skew), and the partial sum of column j has to be delayed by DIM − 1 − j cycles (output deskew), so that all results of one row are output at the same time.
- Each PE has two weight registers (double buffering): the active register is used for computation while the shadow register receives the next weight tile (Section 9.1). Computation with the current weight tile and preloading of the next one can therefore take place at the same time.
- When the MATMUL unit starts a command with WLOAD = 1, the two registers swap roles; this is called a weight swap.
- The weight swap signal travels with the data, stage by stage to the right and downward, so the next command does not have to wait for the data of the previous command to leave the array.
- The weight registers in the PEs store the raw bytes, and preloading does not depend on whether they are INT8 or INT4. The values of `INT4`, `W4`, and `WHI` travel with A, stage by stage to the right, and each PE uses them to interpret the current A and weight bytes.
- NOTE: In INT4 mode, what Figure 2-3 shows as A column k is the byte of column k, which contains two elements of A.

## 3 Parameters

Table 3-1. Parameters

| Name | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `DIM` | natural | 16 | 4, 16, 64 | Number of rows and columns of the PE array |

- `DIM` can only be 4, 16, or 64. The minimum is 4, the maximum is 64, and 16 is the only legal value in between.
- For any other value of `DIM`, elaboration shall fail, and the error message shall contain the string `DIM`. For example, 3, 5, 10, 15, 40, and 65 shall all fail.
- `npu_core_top` has only this one parameter. The constants in Chapter 4 are all derived from `DIM` and shall not be externally configurable.
- For DIM = 4, the timing requirements in Chapter 14 do not apply, and the functional requirements are exactly the same. NOTE: DIM = 4 is used only to shorten functional verification and EDA flow checks.

## 4 Derived constants

The constants in this chapter are not parameters and cannot be configured.

Table 4-1. Derived constants

| Name | Meaning | Formula | DIM = 4 | DIM = 16 | DIM = 64 |
|---|---|---|---|---|---|
| `QDEPTH` | Command queue depth, in entries | 12 | 12 | 12 | 12 |
| `ROW_W` | Width of one scratchpad row, in bits; one row is `DIM` bytes | 8 × DIM | 32 | 128 | 512 |
| `SP_BANKS` | Number of scratchpad banks | 4 | 4 | 4 | 4 |
| `SP_BANK_ROWS` | Rows in each scratchpad bank | 32 × DIM | 128 | 512 | 2048 |
| `SP_ROWS` | Total scratchpad rows | 128 × DIM | 512 | 2048 | 8192 |
| `ACC_BANKS` | Number of accumulator banks | 2 | 2 | 2 | 2 |
| `ACC_BANK_ROWS` | Rows in each accumulator bank | 8 × DIM | 32 | 128 | 512 |
| `ACC_ROWS` | Total accumulator rows | 16 × DIM | 64 | 256 | 1024 |
| `ACC_W` | Width of one INT32 row, in bits | 32 × DIM | 128 | 512 | 2048 |
| `SUM_W` | Width of the partial sums inside the array, in bits, signed | 16 + log2(DIM) | 18 | 20 | 22 |
| `MIN_GAP` | Minimum interval between the starts of two consecutive MATMUL commands, in cycles | 4 | 4 | 4 | 4 |

- The scratchpad capacity is (DIM² ÷ 8) KiB: 2, 32, and 512 KiB for DIM = 4, 16, and 64, respectively.
- The accumulator capacity is (DIM² ÷ 16) KiB: 1, 16, and 256 KiB for DIM = 4, 16, and 64, respectively.

## 5 Clock and reset

### 5.1 Clock

- There is a single clock, `clk_i`, which is supplied externally. All logic is clocked on the rising edge.
- NOTE: The target frequency of `clk_i` is 1000 MHz. This is an assumed value and has not yet been confirmed by synthesis.
- All inputs and outputs are synchronous to `clk_i`, except `rst_n_i` (Section 5.2). No signal crosses clock domains.

### 5.2 Reset

- `rst_n_i` is an active-low reset. When `rst_n_i` is asserted, the internal reset is asserted immediately (asynchronously).
- After rst1 is satisfied, `rst_n_i` can be deasserted at any time; its deassertion does not have to be synchronous to `clk_i`. The internal synchronizer deasserts the internal reset synchronously to `clk_i`.

The following three timing requirements are measured separately:

**rst1** Minimum reset assertion:\
Each time `rst_n_i` is asserted, it shall remain asserted for at least 4 `clk_i` cycles.

**rst2** Wait after reset deassertion:\
`psel_i` and `s_axis_tvalid_i` shall be 0 at each of the first 4 rising edges of `clk_i` after `rst_n_i` is deasserted.\
NOTE: This is the wait time before transfers start, not the reset pulse width.

**rst3** Input ready after reset:\
After `rst_n_i` is deasserted, from the 5th rising edge of `clk_i` onward, `s_axis_tready_o` shall be 1 until the input buffer becomes full for the first time.\
NOTE: rst2 and rst3 count rising edges from the same starting point, so external logic can transfer the first beat at the 5th rising edge at the earliest.

State after reset:

- The registers in Chapter 8 return to their reset values.
- The command queue, input buffer, and output buffer are emptied, and all commands in progress are canceled. Any beat that has not been transferred is also aborted, so requirements to retain data (for example axis2, axis6, and obuf1) do not apply during reset.
- The state machine of Chapter 13 returns to `IDLE`.
- The record that a MATMUL with WLOAD = 1 has been accepted is cleared (Section 9.4).
- The contents of the scratchpad, the accumulator, and the weights inside the PEs are **undefined**. Software shall not submit a command that reads a row that has not been written since reset.

## 6 Interface signal list

Widths are given as expressions of the parameter. For an output port, the reset value is the value that the port has while `rst_n_i` = 0; for an input port, the entry is "—".

### 6.1 Clock and reset interface

Table 6-1. Clock and reset signals

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `clk_i` | in | 1 | Clock | — |
| `rst_n_i` | in | 1 | Active-low reset | — |

### 6.2 APB interface

Table 6-2. APB signals

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `psel_i` | in | 1 | APB4 select | — |
| `penable_i` | in | 1 | APB4 enable; 1 indicates the ACCESS phase | — |
| `pwrite_i` | in | 1 | 1: write; 0: read | — |
| `paddr_i` | in | 12 | Byte address | — |
| `pwdata_i` | in | 32 | Write data | — |
| `pstrb_i` | in | 4 | Write strobes, one bit per byte; only 0xF is accepted | — |
| `prdata_o` | out | 32 | Read data, valid only in the ACCESS phase of a read | Undefined |
| `pready_o` | out | 1 | Always 1 in the ACCESS phase | 0 |
| `pslverr_o` | out | 1 | Error response, valid only in the ACCESS phase | 0 |

- **apb1** Each transfer has two phases, SETUP and ACCESS, for a total of 2 cycles; `pready_o` is always 1 in the ACCESS phase, with no wait states.
- **apb2** When the address is not in the register map of Chapter 8, or when `paddr_i`[1:0] is not 0, reads return 0, writes are ignored, and `pslverr_o` = 0.
- **apb3** When `pstrb_i` is not 0xF on a write, the write is ignored regardless of the address, no command is submitted, and `pslverr_o` = 1. This rule takes priority over apb2 and apb4.
- **apb4** Writes to `STATUS` are ignored; a rejected command is reported only in `ERROR`. In both cases `pslverr_o` is 0.
- **apb5** On a read, `pstrb_i` is ignored and `pslverr_o` = 0.
- **apb6** The effect of a write shall be visible to the next APB transfer. See tr8 in Section 14.2 for details; this rule also applies to DIM = 4.

<!-- page -->

### 6.3 AXI-Stream interface

Table 6-3. Input stream signals

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `s_axis_tdata_i` | in | `8*DIM` | One scratchpad row: `DIM` INT8 values or 2 × DIM INT4 values; 128 bits for DIM = 16, 512 bits for DIM = 64 | — |
| `s_axis_tvalid_i` | in | 1 | Input data valid | — |
| `s_axis_tready_o` | out | 1 | The input buffer has a free entry | 0 |

Table 6-4. Output stream signals

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `m_axis_tdata_o` | out | `8*DIM` | One INT8 row, or one quarter of an INT32 row | Undefined |
| `m_axis_tvalid_o` | out | 1 | Output data valid; `m_axis_tdata_o` is valid only when this signal is 1 | 0 |
| `m_axis_tready_i` | in | 1 | The receiver can accept data | — |

The rules are the same for both directions. In the rules below, `tvalid`, `tready`, and `tdata` refer to the signals of both directions. The transmitter is the side that drives `tvalid`, and the receiver is the side that drives `tready`.

- **axis1** When `tvalid` and `tready` are both 1, one handshake completes at the rising edge of `clk_i`, and the data transferred is called a beat (a transfer in the Arm AXI-Stream specification).
- **axis2** After `tvalid` is asserted, it shall not be deasserted until the beat has been transferred, and `tdata` shall not change during that time. The assertion of `rst_n_i` is an exception (Section 5.2).
- **axis3** The transmitter shall not wait for `tready` to be 1 before asserting `tvalid`. The receiver may assert `tready` first, and may deassert it at any time; `s_axis_tready_o` is also subject to the restriction in axis6.
- **axis4** Every beat is a full `DIM` bytes. There is no `tkeep` or `tlast`; the number of beats is determined by the `ROWS` field of the command. If external logic sends an incorrect number of beats, the hardware does not report it. NOTE: If too few beats are sent, the LOAD waits indefinitely, or consumes data intended for the next LOAD; if too many beats are sent, the extra beats are consumed by the next LOAD. Once data intended for another LOAD has been consumed, all later data is written to the wrong rows.
- **axis5** Input data is in the order in which the `LOAD` commands are accepted, and each row of a `LOAD` is exactly one beat.
- **axis6** When there is no `LOAD` to execute yet, the hardware shall be able to receive 2 beats into the input buffer in advance, and it sets `s_axis_tready_o` to 0 only after the buffer is full. These beats are kept for the next `LOAD` and shall not be lost. `s_axis_tready_o` is 0 during reset (Table 6-3); the time until it first becomes 1 does not violate this rule; for the latest time at which it becomes 1, see rst3.
- **axis7** External logic shall handle three activities independently of each other: data input, data output, and command submission. It shall not wait until all input has been sent before starting to receive output, and it shall not wait until the data has been sent before submitting the corresponding `LOAD`.

Example for axis7 (DIM = 16): the following commands are submitted in order: a MATMUL, a STORE, a MATMUL that has to wait for this STORE, and an unrelated LOAD. If external logic waits until the LOAD data has been sent before receiving output, the STORE cannot complete, the later MATMUL and LOAD cannot be issued, and a deadlock results (each side waits for the other, and neither can continue).

<!-- page -->

### 6.4 Data order

Data is in little-endian order: lower-numbered elements occupy the lower bits, and the lowest byte of each INT32 element is in the lowest 8 bits of that element.

- **INT8 beat:** Column j (j = 0 to DIM−1) is in `tdata`[8j+7:8j]. The format is the same for input and output.
- **INT4 input:** One byte holds two signed INT4 elements; in INT4 mode, the lower-numbered element is in the low 4 bits. The byte of column k is `tdata`[8k+7:8k] (k = 0 to DIM−1).
- **INT4 mode A:** One row has 2 × DIM elements. A[i][2k] is in the byte of column k, bits [3:0], and A[i][2k+1] is in bits [7:4].
- **INT4 mode weights:** In the byte at row k, column j of the weight tile, bits [3:0] are B[2k][j] and bits [7:4] are B[2k+1][j]. NOTE: For A, two adjacent elements of the same row are packed together; for the weights, two vertically adjacent elements of the same column are packed together.
- **W4 mode weights:** In the byte at row k, column j of the weight tile, bits [3:0] are B[k][j] and bits [7:4] are B[DIM+k][j]. The order of A is the same as for INT8. NOTE: This differs from the weights in INT4 mode: the two elements packed together here are `DIM` rows apart, so A does not have to be rearranged.
- **INT32 output:** One row is split into 4 beats. Beat b (b = 0 to 3) carries columns b × DIM/4 to (b+1) × DIM/4 − 1; element e of the beat is in `tdata`[32e+31:32e].

Table 6-5. INT32 beats: column numbers in each beat of one INT32 output row

| Beat | DIM = 4 | DIM = 16 | DIM = 64 |
|---|---|---|---|
| 0 | 0 | 0 to 3 | 0 to 15 |
| 1 | 1 | 4 to 7 | 16 to 31 |
| 2 | 2 | 8 to 11 | 32 to 47 |
| 3 | 3 | 12 to 15 | 48 to 63 |

![Figure 6-1. Stream handshake and INT32 beat order](figures/fig5_stream_timing_en.svg)

## 7 Memory map

There is only one address block on APB. The scratchpad and the accumulator are not in the APB address space and can be accessed only through commands.

Table 7-1. Address blocks

| Block | Base address | Size (bytes) | Data width (bits) | Usage |
|---|---|---|---|---|
| `csr` | 0x0 | 4096 | 32 | registers |

- Byte order is little-endian: `pwdata_i`[7:0] and `prdata_o`[7:0] correspond to the lowest byte address.
- Only 32-bit accesses are supported.

## 8 Register map

### 8.1 Register summary

Table 8-1. Register summary

| Offset | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 0x0 | `CMD_SP` | RW | Scratchpad addresses | 0x0 |
| 0x4 | `CMD_ACC` | RW | Accumulator address | 0x0 |
| 0x8 | `CMD_PUSH` | RW | Other command fields; a write submits the command | 0x0 |
| 0xC | `STATUS` | RO | Free entries in the command queue | 0xC |
| 0x10 | `ERROR` | RW1C | Reason a command was rejected | 0x0 |

- Every register is 32 bits. RW is readable and writable, RO is read-only, and RW1C is cleared by writing 1 and unchanged by writing 0.
- Bits not listed in the tables of the following sections read as 0, and writes to them are ignored.
- Section 9.2 gives the legal ranges of the command fields.

### 8.2 CMD_SP register

Table 8-2. CMD_SP (offset 0x0) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 15:0 | `SP_ADDR` | RW | LOAD destination row, or MATMUL start row for reading A | 0x0 |
| 31:16 | `W_ADDR` | RW | MATMUL start row for reading the weights | 0x0 |

### 8.3 CMD_ACC register

Table 8-3. CMD_ACC (offset 0x4) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 15:0 | `ACC_ADDR` | RW | MATMUL destination row, or STORE start row | 0x0 |

### 8.4 CMD_PUSH register

Table 8-4. CMD_PUSH (offset 0x8) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 1:0 | `OP` | RW | Command type: 1 is LOAD, 2 is MATMUL, 3 is STORE, 0 is illegal | 0x0 |
| 2 | `WLOAD` | RW | 1: preload new weights; 0: reuse the weights in the array | 0x0 |
| 3 | `ACCUM` | RW | 1: add to the existing accumulator value; 0: overwrite | 0x0 |
| 4 | `FMT` | RW | 0: INT8 output; 1: INT32 output | 0x0 |
| 5 | `INT4` | RW | With W4 = 0, MATMUL data type of A and the weights; 0: both are INT8; 1: both are INT4 | 0x0 |
| 6 | `W4` | RW | 1: for MATMUL, A is INT8 and the weights are INT4; 0: `INT4` selects the types of A and the weights | 0x0 |
| 7 | `WHI` | RW | With W4 = 1, which half of the weights MATMUL uses; 0: the low 4 bits of each byte; 1: the high 4 bits | 0x0 |
| 12:8 | `SHIFT` | RW | Right-shift amount for INT8 output, 0 to 31 | 0x0 |
| 31:16 | `ROWS` | RW | Number of rows | 0x0 |

- Writing this register submits one command; the other fields are taken from the current values of `CMD_SP` and `CMD_ACC`.
- The written value is stored and can be read back whether or not the command is accepted. Reading does not submit a command.
- The bits that can be written and read back are `0xFFFF1FFF`; all other bits read as 0, and writes to them are ignored.

### 8.5 STATUS register

Table 8-5. STATUS (offset 0xC) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 3:0 | `FREE` | RO | Free entries in the command queue, 0 to 12 | 0xC |

- `FREE` = 12 means that all accepted commands have completed and have been released, and that all output data has been transferred.

### 8.6 ERROR register

Table 8-6. ERROR (offset 0x10) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 0 | `BAD_OP` | RW1C | `OP` is 0 | 0x0 |
| 1 | `BAD_ROWS` | RW1C | `ROWS` is out of range | 0x0 |
| 2 | `BAD_ADDR` | RW1C | An address is out of range | 0x0 |
| 3 | `NO_WEIGHT` | RW1C | WLOAD = 0, but no MATMUL with WLOAD = 1 has been accepted since reset | 0x0 |
| 4 | `QUEUE_FULL` | RW1C | The command queue has no free entry | 0x0 |

- Section 9.4 gives the conditions that set these bits. At most one bit is 1 at any time. NOTE: This is because new commands are no longer checked while `ERROR` is not 0.

## 9 Commands

### 9.1 Command operation

Table 9-1. Commands

| OP | Name | Operation |
|---|---|---|
| 1 | `LOAD` | Receives ROWS rows from `s_axis` and writes them to scratchpad rows SP_ADDR to SP_ADDR + ROWS − 1 |
| 2 | `MATMUL` | Reads ROWS rows of A starting at scratchpad row SP_ADDR, multiplies them by the weights, and writes the result to (ACCUM = 0) or adds it to (ACCUM = 1) accumulator rows ACC_ADDR to ACC_ADDR + ROWS − 1 |
| 3 | `STORE` | Reads ROWS rows starting at accumulator row ACC_ADDR and sends them on `m_axis` |

Row order:

- For LOAD, beat i (i = 0 to ROWS−1) is written to row SP_ADDR + i.
- STORE sends rows ACC_ADDR + i (i = 0 to ROWS−1) in order. With FMT = 0, each row is one beat; with FMT = 1, each row is 4 beats, and all 4 beats are sent before the next row.

MATMUL weights:

- WLOAD = 1: `DIM` rows starting at scratchpad row W_ADDR are first read and preloaded as the new weights.
- WLOAD = 0: the weights used by the previous MATMUL are reused, that is, the same bytes in the PEs.
- In INT8 mode, row W_ADDR + k holds row k of B (k = 0 to DIM−1), and column j is B[k][j].
- In INT4 mode, row W_ADDR + k holds rows 2k and 2k+1 of B (k = 0 to DIM−1); in the byte of column j, bits [3:0] are B[2k][j] and bits [7:4] are B[2k+1][j].
- In W4 mode, row W_ADDR + k holds rows k and DIM+k of B (k = 0 to DIM−1); in the byte of column j, bits [3:0] are B[k][j] and bits [7:4] are B[DIM+k][j]. Each MATMUL uses only one half, selected by `WHI`.
- NOTE: The hardware handles the sequence in which the weights are fed into the PE array; it is not visible to software.

The MATMUL `INT4`, `W4`, and `WHI` fields:

- For each MATMUL, A and the weights shall be interpreted according to the `INT4`, `W4`, and `WHI` values of that command.
- When W4 = 1, `INT4` is ignored. When W4 = 0, `WHI` is ignored.
- When WLOAD = 0 and any of these three fields differs from that of the previous MATMUL, the command is legal. The same weight bytes in the PEs shall be interpreted according to the fields of the current command. NOTE: In W4 mode, one load of a weight tile is enough for one computation with WHI = 0 and one with WHI = 1.
- INT8 mode, INT4 mode, and W4 mode MATMUL commands can run back-to-back. When their execution overlaps, these three fields of one MATMUL shall not affect the result of any other MATMUL.
- LOAD and STORE ignore `INT4`, `W4`, and `WHI` (Table 9-2). LOAD writes the bytes of each beat to the scratchpad exactly as received.

Each MATMUL processes only one weight tile and at most `DIM` rows of A. One weight tile is `DIM` scratchpad rows of `DIM` bytes each: in INT8 mode, it is `DIM` rows × `DIM` columns of B; in INT4 mode and W4 mode, it is 2 × DIM rows × `DIM` columns of B. In W4 mode, one MATMUL processes only `DIM` of these rows. NOTE: Software splits larger matrices into tiles (tiling, Sections 17.1, 17.5, and 17.6).

### 9.2 Legal field ranges

Table 9-2. Field ranges

| Field | LOAD | MATMUL | STORE |
|---|---|---|---|
| `ROWS` | 1 to `SP_ROWS` | 1 to `DIM` | 1 to `ACC_ROWS` |
| `SP_ADDR` | SP_ADDR + ROWS ≤ `SP_ROWS` | SP_ADDR + ROWS ≤ `SP_ROWS` | Ignored |
| `W_ADDR` | Ignored | When WLOAD = 1, W_ADDR + DIM ≤ `SP_ROWS`; when WLOAD = 0, ignored | Ignored |
| `ACC_ADDR` | Ignored | ACC_ADDR + ROWS ≤ `ACC_ROWS` | ACC_ADDR + ROWS ≤ `ACC_ROWS` |
| `WLOAD` | Ignored | 0 or 1 | Ignored |
| `ACCUM` | Ignored | 0 or 1 | Ignored |
| `FMT` | Ignored | Ignored | 0 or 1 |
| `INT4` | Ignored | With W4 = 0, 0 or 1; with W4 = 1, ignored | Ignored |
| `W4` | Ignored | 0 or 1 | Ignored |
| `WHI` | Ignored | With W4 = 1, 0 or 1; with W4 = 0, ignored | Ignored |
| `SHIFT` | Ignored | Ignored | When FMT = 0, 0 to 31; when FMT = 1, ignored |

- Address addition uses 17 bits and shall not wrap around to 0.
- Any value in an "Ignored" field has no effect on the result and does not raise an error.
- Row ranges can span banks.

### 9.3 Submission

When a write to `CMD_PUSH` completes its ACCESS phase with `pstrb_i` = 0xF, one command is checked. The command is either accepted or rejected; the check does not add APB wait states.

### 9.4 Legality check

The conditions in the table below are checked from top to bottom, and only the first condition that is true takes effect.

Table 9-3. Command checks

| Order | Condition | Result |
|---|---|---|
| 0 | `ERROR` is not 0 | Rejected; `ERROR` is unchanged |
| 1 | `OP` = 0 | Rejected; `BAD_OP` is set to 1 |
| 2 | `ROWS` is outside the range in Table 9-2 | Rejected; `BAD_ROWS` is set to 1 |
| 3 | Any address not marked "Ignored" in Table 9-2 is outside its range | Rejected; `BAD_ADDR` is set to 1 |
| 4 | MATMUL with WLOAD = 0, and no MATMUL with WLOAD = 1 has been accepted since reset | Rejected; `NO_WEIGHT` is set to 1 |
| 5 | `FREE` = 0 | Rejected; `QUEUE_FULL` is set to 1 |
| 6 | None of the above is true | Accepted; occupies one queue entry |

- The check in order 5 uses the value of `FREE` before it is updated in that cycle; an entry released in the same cycle does not count.
- Rejected commands are not executed and do not occupy a queue entry; they only update `ERROR` (as specified in Table 9-3), and the value written to `CMD_PUSH` is still stored (Section 8.4). Commands already accepted are not affected and run to completion.
- After software writes 1 to clear `ERROR`, commands can be submitted again.
- NOTE: `ERROR` does not record which command caused the error.
- No error can occur after a command is accepted. If its data never arrives, a LOAD waits indefinitely; only a reset can end it.
- When a `LOAD` is rejected, the 0 to 2 beats already received in the input buffer are not discarded; they are kept for the next accepted `LOAD`.

### 9.5 Command queue

Each command occupies one queue entry from acceptance to release (equivalent to in-order retirement). The queue has 12 entries, so the number of accepted commands that have not been released is at most 12.

Table 9-4. FREE updates

| Event | Change in `FREE` |
|---|---|
| One command is accepted | Decreases by 1 |
| The oldest command in the queue has completed | Its entry is released; increases by 1 |
| The newer command has completed, but the older command has not | Unchanged; waits for the older command to be released first |

- Entries are released in the order of acceptance, at most one entry per cycle.
- When one command is accepted and another is released in the same cycle, `FREE` does not change.
- Each LOAD should transfer at most about 8 × DIM rows and should be interleaved with MATMUL commands. NOTE: During a very long LOAD, later MATMUL commands that have already completed continue to occupy queue entries.

![Figure 9-1. Life of a queue entry](figures/fig7_queue_en.svg)

## 10 On-chip memories

Table 10-1. Memories

| Memory | Contents of one row | Rows per bank | Banks | Ports per bank |
|---|---|---|---|---|
| scratchpad | `DIM` bytes: `DIM` INT8 values or 2 × DIM INT4 values | `SP_BANK_ROWS` | 4 | Single-port (1RW): reads one row or writes one row per cycle |
| accumulator | `DIM` INT32 values | `ACC_BANK_ROWS` | 2 | 1R1W: can read one row and write one row per cycle |

- All addresses are in units of rows. The bank number is the quotient of the address divided by the rows per bank, and the address within the bank is the remainder.
- Elements in lower-numbered columns occupy the lower bits: column j is in bits [8j+7:8j] of an INT8 row and in bits [32j+31:32j] of an INT32 row. For INT4 rows, see Section 6.4.
- Only full-row writes are supported; there are no byte write enables.
- For both the scratchpad and the accumulator, a request is accepted when the SRAM samples that request, at a rising edge of `clk_i`; this applies to both reads and writes. The write of one row also takes place at that same rising edge. NOTE: If the request is first stored in a register in front of the SRAM, the rising edge that stores it in that register does not count.
- The scratchpad read latency is 1 cycle: data is available 1 cycle after the read request is accepted.
- When the same accumulator address is read and written in the same cycle, the read returns the old value.
- The contents have no reset and no initial value.

### 10.1 Priority within one bank

When one bank receives access requests in the same cycle that cannot be served simultaneously, this is called a bank conflict, and the table below defines the order.

Table 10-2. Arbitration: rules when one bank receives several access requests at the same time

| Bank | Requests | Rule |
|---|---|---|
| scratchpad | MATMUL read of A, MATMUL read of weights, LOAD write | The read of A has the highest priority, the read of weights is next, and the LOAD write is last; only one access is performed per cycle |
| accumulator | MATMUL with ACCUM = 1 (uses read and write), STORE read | MATMUL has priority; STORE waits |
| accumulator | MATMUL with ACCUM = 0 (uses write only), STORE read | Can proceed simultaneously |

- Accesses to different banks do not affect each other.
- As a result, neither LOAD nor STORE makes MATMUL wait for a bank.
- NOTE: LOAD is not subject to starvation (waiting for a bank indefinitely). Before the LOAD completes, the queue can accept at most 11 more commands; any MATMUL among them no longer uses the bank after it has read A and the weights.
- Simultaneous MATMUL reads of A, MATMUL reads of weights, LOAD writes of A, and LOAD writes of weights should each use a different bank.

## 11 Arithmetic

### 11.1 Multiply-accumulate (MAC) inside the array

For i = 0 to ROWS−1 and j = 0 to DIM−1, in INT8 mode:

`P[i][j] = wrap( Σ(k = 0 to DIM−1) A[i][k] × W[k][j], SUM_W )`

- A[i][k] is scratchpad row SP_ADDR + i, column k. W[k][j] is row k, column j of the current weight tile. Both are signed INT8, and the product is 16 bits.
- NOTE: The maximum absolute value of the sum is DIM × 16384, which `SUM_W` can represent, so the wrap never actually changes the value.

In INT4 mode:

`P[i][j] = wrap( Σ(k = 0 to DIM−1) ( Alo[i][k] × Wlo[k][j] + Ahi[i][k] × Whi[k][j] ), SUM_W )`

- Alo[i][k] and Ahi[i][k] come from the byte at scratchpad row SP_ADDR + i, column k: they are its low 4 bits and high 4 bits. Wlo[k][j] and Whi[k][j] come from the byte at row k, column j of the current weight tile: they are its low 4 bits and high 4 bits. All four are signed INT4.
- NOTE: With the data order in Section 6.4, this equals an inner product with K = 2 × DIM, that is, over m = 0 to 2 × DIM − 1, the sum of A[i][m] × B[m][j].
- NOTE: Each PE result, which is the sum of two products, is in the range −112 to 128. The maximum absolute value of the total is DIM × 128, so `SUM_W` does not need to be wider.

In W4 mode:

`P[i][j] = wrap( Σ(k = 0 to DIM−1) A[i][k] × Wn[k][j], SUM_W )`

- With WHI = 0, Wn[k][j] is the low 4 bits, and with WHI = 1, it is the high 4 bits, of the byte at row k, column j of the current weight tile; both are signed INT4. A[i][k] is the same as in INT8 mode.
- NOTE: The product of each PE ranges from −1016 to 1024. The maximum absolute value of the sum is DIM × 1024, so `SUM_W` does not have to be wider.
- Sections 11.2 and 11.3 apply regardless of whether the command is in INT8 mode, INT4 mode, or W4 mode.

### 11.2 Accumulation

`ACC[ACC_ADDR + i][j] = wrap( (ACCUM = 1 ? old value : 0) + P[i][j], 32 )`

- On INT32 overflow the value **wraps and does not saturate**.
- NOTE: When accumulation starts from 0, INT8 mode with K ≤ 131071, INT4 mode with K ≤ 33554431, and W4 mode with K ≤ 2097151 are guaranteed not to overflow INT32.

### 11.3 INT8 output: shift, rounding, and saturation

Here x is one INT32 element of the accumulator and n is `SHIFT` (0 to 31).

Table 11-1. Requantization steps, INT8 output

| Step | Formula |
|---|---|
| 1 Shift | q = x >>> n, an arithmetic right shift, equal to x divided by 2 to the power of n, rounded toward negative infinity |
| 2 Guard bit (the highest bit shifted out) | n ≥ 1: g = x[n−1]; n = 0: g = 0 |
| 3 Sticky bit (OR of the other bits shifted out) | n ≥ 2 and x[n−2:0] not all 0: s = 1; otherwise s = 0 |
| 4 Round increment | c = g AND (s OR q[0]) |
| 5 Round | t = q + c, using 33 bits |
| 6 Saturate | y = min( max(t, −128), 127 ) |

- The rounding mode is round-half-even: an exact half (g = 1 and s = 0) is rounded to the even neighbor.
- The scale factor can only be 2 to the power of −n, with n = 0 to 31.
- For INT32 output (FMT = 1), x is sent directly, without these steps.

![Figure 11-1. INT32 to INT8 requantization datapath](figures/fig6_requant_en.svg)

### 11.4 Example 1: multiplication and requantization

INT8 mode. A is 2 × 3 and B is 3 × 2; the remaining columns and rows are padded with 0.

Table 11-2. Example 1 inputs

| Row | A | B |
|---|---|---|
| 0 | [1, −2, 3] | [10, −3] |
| 1 | [127, −128, 5] | [4, 7] |
| 2 | — | [−6, 2] |

Table 11-3. Example 1 results

| Item | Result row 0 | Result row 1 |
|---|---|---|
| INT32, column 0 | 10 − 8 − 18 = −16 | 1270 − 512 − 30 = 728 |
| INT32, column 1 | −3 − 14 + 6 = −11 | −381 − 896 + 10 = −1267 |
| SHIFT = 3, column 0 | −16 ÷ 8 = −2 → −2 | 728 ÷ 8 = 91 → 91 |
| SHIFT = 3, column 1 | −11 ÷ 8 = −1.375 → −1 | −1267 ÷ 8 = −158.375 → −158 → saturated to −128 |
| Same MATMUL repeated with ACCUM = 1, INT32 | [−32, −22] | [1456, −2534] |

### 11.5 Example 2: exact half and saturation

SHIFT = 3.

Table 11-4. Example 2, exact half and saturation

| x | x ÷ 8 | q | g | s | c | t | y |
|---|---|---|---|---|---|---|---|
| 20 | 2.5 | 2 | 1 | 0 | 0 | 2 | 2 |
| 28 | 3.5 | 3 | 1 | 0 | 1 | 4 | 4 |
| −20 | −2.5 | −3 | 1 | 0 | 1 | −2 | −2 |
| −28 | −3.5 | −4 | 1 | 0 | 0 | −4 | −4 |
| 1020 | 127.5 | 127 | 1 | 0 | 1 | 128 | 127 |
| −1028 | −128.5 | −129 | 1 | 0 | 1 | −128 | −128 |
| −1036 | −129.5 | −130 | 1 | 0 | 0 | −130 | −128 |

### 11.6 Example 3: bit width and overflow

INT8 mode. All elements of A and B are −128, and K = DIM.

Table 11-5. Example 3, bit width and overflow

| Item | DIM = 16 | DIM = 64 |
|---|---|---|
| One element, DIM × 16384 | 262144 | 1048576 |
| Bits required, signed | 20 | 22 |
| Wrong result with 1 bit fewer | −262144 | −1048576 |
| Accumulation count at which the sum reaches exactly 2147483648 | 8192 | 2048 |
| Result after that accumulation, with wrap | −2147483648 | −2147483648 |

### 11.7 Example 4: INT4 packing and multiplication

INT4 mode. A is 2 × 4 and B is 4 × 2; the remaining elements are padded with 0.

Table 11-6. Example 4 inputs

| Row | A | B |
|---|---|---|
| 0 | [−8, 7, 3, −5] | [−8, 3] |
| 1 | [5, −8, −1, 6] | [−2, −8] |
| 2 | — | [7, −1] |
| 3 | — | [−4, 5] |

Table 11-7. Example 4 packed rows: A and the weight tile after packing; all bits not listed are 0

| Scratchpad row | Column 0 byte | Column 1 byte | [15:0] of this row |
|---|---|---|---|
| A row 0 | low −8, high 7 → 0x78 | low 3, high −5 → 0xB3 | 0xB378 |
| A row 1 | low 5, high −8 → 0x85 | low −1, high 6 → 0x6F | 0x6F85 |
| Weight tile row 0 | low −8, high −2 → 0xE8 | low 3, high −8 → 0x83 | 0x83E8 |
| Weight tile row 1 | low 7, high −4 → 0xC7 | low −1, high 5 → 0x5F | 0x5FC7 |

Table 11-8. Example 4 results

| Item | Result row 0 | Result row 1 |
|---|---|---|
| INT32, column 0 | 64 − 14 + 21 + 20 = 91 | −40 + 16 − 7 − 24 = −55 |
| INT32, column 1 | −24 − 56 − 3 − 25 = −108 | 15 + 64 + 1 + 30 = 110 |
| SHIFT = 3, column 0 | 91 ÷ 8 = 11.375 → 11 | −55 ÷ 8 = −6.875 → −7 |
| SHIFT = 3, column 1 | −108 ÷ 8 = −13.5 → −14 | 110 ÷ 8 = 13.75 → 14 |
| Same bytes again: WLOAD = 0, ACCUM = 0, INT4 = 0, INT32 | [1509, −22315] | [−3375, 25920] |

- NOTE: The last row is the result when `INT4` changes. The weight bytes in the PEs have not changed; they are simply interpreted as INT8.
- NOTE: When all elements of A and B are −8 and K = 2 × DIM, one element is DIM × 128; with DIM = 16, this is 2048, and with DIM = 64, it is 8192.

### 11.8 Example 5: W4 packing and multiplication

W4 mode. A is 2 × (DIM + 2) and B is (DIM + 2) × 2. In A, only columns 0 and 1 and columns DIM and DIM+1 are not 0; in B, only rows 0 and 1 and rows DIM and DIM+1 are not 0. Both A and B are padded with 0 to K = 2 × DIM.

Table 11-9. Example 5 inputs

| Item | First row | Second row |
|---|---|---|
| A, columns 0 and 1, row 0 and row 1 | [−128, 127] | [5, −7] |
| A, columns DIM and DIM+1, row 0 and row 1 | [100, −3] | [−128, 64] |
| B, rows 0 and 1 | [−8, 3] | [7, −2] |
| B, rows DIM and DIM+1 | [−4, 5] | [6, −8] |

Table 11-10. Example 5 packed rows (the weight tile after packing); all bits not listed are 0

| Scratchpad row | Byte of column 0 | Byte of column 1 | Bits [15:0] of this row |
|---|---|---|---|
| Weight tile, row 0 | Low −8, high −4 → 0xC8 | Low 3, high 5 → 0x53 | 0x53C8 |
| Weight tile, row 1 | Low 7, high 6 → 0x67 | Low −2, high −8 → 0x8E | 0x8E67 |

Table 11-11. Example 5 results

| Item | Result row 0 | Result row 1 |
|---|---|---|
| 1st MATMUL: WLOAD = 1, ACCUM = 0, WHI = 0, A columns 0 to DIM−1, INT32 | [1913, −638] | [−89, 29] |
| 2nd MATMUL: WLOAD = 0, ACCUM = 1, WHI = 1, A columns DIM to 2 × DIM − 1, INT32 | [1495, −114] | [807, −1123] |
| After the 2nd, SHIFT = 4, INT8 | [93, −7] | [50, −70] |

- NOTE: For the 1st, row 0, column 0 is −128 × −8 + 127 × 7 = 1024 + 889 = 1913; the 2nd adds 100 × −4 + −3 × 6 = −418, which gives 1495.
- The `CMD_PUSH` values of the two commands are 0x20046 and 0x200CA, in this order.

## 12 Command ordering

### 12.1 Issue

- **ord1** Commands are issued in the order of acceptance (in-order issue), at most one per cycle. When the oldest unissued command cannot be issued, all later commands shall wait.
- **ord2** LOAD, MATMUL, and STORE each have one execution unit, and the three units can run at the same time.
- **ord3** Each unit executes commands in the order of issue. The LOAD unit and the STORE unit each hold at most 2 commands that have not completed: 1 executing and 1 waiting.
- **ord4** The MATMUL unit holds at most 3 commands: 1 executing and 2 waiting. Each command occupies one slot from issue until max(ROWS, 4) cycles after its start; the slot does not need to be held until the command completes (Section 14.1 defines the start). NOTE: Holding 3 commands allows preloading of the weight tile for the command after next to start in the same cycle as the switch to the next command.
- **ord5** Before a command is issued, its row ranges are compared with those of every older command that has not completed. If a condition in Table 12-1 is true, the command shall wait until that older command completes.

### 12.2 Dependencies

Table 12-1. Dependencies: which older commands a new command shall wait for

| New command | Older LOAD | Older MATMUL | Older STORE |
|---|---|---|---|
| LOAD | No wait | The scratchpad range written by the new LOAD overlaps a range read by the older MATMUL for A or the weights (WAR) | No wait |
| MATMUL | Any range read by the new MATMUL for A or the weights overlaps the scratchpad range written by the older LOAD (RAW) | The accumulator ranges overlap and the two ACC_ADDR values differ (WAW; when the new command has ACCUM = 1, also RAW; when the older command has ACCUM = 1, also WAR) | The accumulator ranges overlap (WAR) |
| STORE | No wait | The accumulator ranges overlap (RAW) | No wait |

- NOTE: The hazard type is in parentheses: RAW is read after write, WAR is write after read, WAW is write after write.
- NOTE: LOAD and LOAD, or STORE and STORE, are executed in order by the same unit, so no wait is needed.
- MATMUL with WLOAD = 0 has no weight range. With WLOAD = 1, the weight range is `DIM` rows. `INT4`, `W4`, and `WHI` do not affect the dependencies.
- Each range is [start row, start row + number of rows − 1]. Ranges overlap only if they share at least one row; adjacent ranges do not overlap.

### 12.3 Completion

- **LOAD:** The last row has been written to the scratchpad.
- **MATMUL:** The last row has been written to the accumulator and can be read in the next cycle.
- **STORE:** The last beat has been transferred.

### 12.4 Consecutive MATMUL commands with the same ACC_ADDR

When two MATMUL commands have the same `ACC_ADDR`, no wait is needed. Two successive reads of the same row are at least `MIN_GAP` = 4 cycles apart, so the accumulator read-modify-write (read, add, write) shall satisfy the following:

- **acc1** When the accumulator accepts a read request for one row in cycle t, that row is written no later than cycle t + 3, and a read of that row in cycle t + 4 shall return the new value.

NOTE: If the write is 1 cycle late, the next command reads the old value and one accumulation is lost without any error indication. When the `ACC_ADDR` values differ but the ranges overlap, the interval can be as short as 1 cycle, so the new command needs to wait (Table 12-1).

## 13 State machine

The MATMUL unit has one state machine, named `exec_state`, with reset state `IDLE`. NOTE: The other units have only counters and flags for each command, and no state machine.

State timing is based on the cycle in which the scratchpad accepts a read request, not on the cycle in which the read data returns. The request is accepted at the rising edge at which the SRAM samples that request (Chapter 10).

When there is a request register in front of the SRAM, `exec_state`, `nxt`, `w_ok`, and `last` may all be early by the same number of cycles; for checking, these four signals are all moved that number of cycles later, and the moved signals shall comply with Table 13-1 and Table 13-2. The moved `nxt` is later than the actual issue by the same number of cycles, which is allowed. Only these four signals may be early: start, E, and the time at which a slot becomes free in ord4 are still calculated from the rising edge at which the SRAM samples the request.

Table 13-1. States

| State | Operation | Initial state |
|---|---|---|
| `IDLE` | No command to execute; weights are not read | Yes |
| `WEIGHT_WAIT` | Reads weights only, one row per cycle; reading of A cannot start yet | No |
| `COMPUTE` | During the first ROWS cycles, reads one row of A per cycle; at the same time reads the weights of the next command (when WLOAD = 1) | No |

Signals used in the conditions:

- `nxt`: the next command to execute has been issued to this unit.
- `w_ok`: that command has WLOAD = 0, or the scratchpad has accepted the read requests for all of its `DIM` weight rows. The cycle in which the request for the last row is accepted also counts; the condition shall not wait until the data is read back.
- `last`: this is the max(ROWS, 4)-th cycle of the current command.

Table 13-2. State transitions, evaluated once per cycle

| Current state | Condition | Next state | Action |
|---|---|---|---|
| `IDLE` | nxt = 1 and w_ok = 1 | `COMPUTE` | Start this command |
| `IDLE` | nxt = 1 and w_ok = 0 | `WEIGHT_WAIT` | Wait for the weights |
| `IDLE` | nxt = 0 | `IDLE` | No command |
| `WEIGHT_WAIT` | w_ok = 1 | `COMPUTE` | Start this command |
| `WEIGHT_WAIT` | w_ok = 0 | `WEIGHT_WAIT` | Keep waiting for the weights |
| `COMPUTE` | last = 1, nxt = 1, w_ok = 1 | `COMPUTE` | Start the next command |
| `COMPUTE` | last = 1, nxt = 1, w_ok = 0 | `WEIGHT_WAIT` | Wait for the weights of the next command |
| `COMPUTE` | last = 1, nxt = 0 | `IDLE` | No next command |
| `COMPUTE` | last = 0 | `COMPUTE` | Continue the current command |

- Whenever a new command starts in `COMPUTE` (Figure 13-1, transitions 1, 4, and 6), if its WLOAD = 1, a weight swap is performed: the two weight registers in each PE swap roles.
- Weights are not read in `IDLE`, even when nxt = 1. Reading the weights of this command starts only after `WEIGHT_WAIT` is entered. NOTE: This adds 1 cycle, which the limit in tr2a already includes.
- Reading the weights of the next command can start as early as the cycle in which the current command starts in `COMPUTE`. The previous item does not affect preloading during `COMPUTE`.
- When the read of A and the read of weights target the same bank, the read of A has priority and the read of weights waits.

![Figure 13-1. exec_state diagram; the numbers follow Table 13-2 from top to bottom](figures/fig3_exec_fsm_en.svg)

## 14 Timing requirements

This chapter applies to DIM = 16 and DIM = 64. It specifies cycle counts, not setup and hold times. All of tr1 to tr8 shall be met, and each of them shall have a test. INT8 mode, INT4 mode, and W4 mode have the same limits.

### 14.1 How cycles are counted

The rising edges of `clk_i` are numbered in sequence. Each event occurs on one particular rising edge, and the number of cycles between two events is the difference between the two numbers. Cycle t is the clock period that ends at rising edge t, so a read request accepted at rising edge t is accepted in cycle t. The rising edge at which the scratchpad accepts a request is the rising edge at which the SRAM samples that request (Chapter 10).

Table 14-1. Events: the rising edge on which each event occurs

| Event | Rising edge |
|---|---|
| Accept | The write to `CMD_PUSH` completes its ACCESS phase and the command is accepted |
| Start | The scratchpad accepts the MATMUL read request for the first row of A |
| Done (completion) | LOAD: the last row is written to the scratchpad. MATMUL: the last row is written to the accumulator. STORE: the last beat is transferred |
| Release | The queue entry of this command is released; `FREE` increases by 1, but is unchanged if another command is accepted at the same rising edge |

**Earliest issue time E** is the earliest time at which a command can be issued to its execution unit. E is the latest of the following times; an item with no corresponding command is not considered. All of these times are calculated from the events in the table above and are independent of the cycle in which the hardware actually issues the command:

1. The time at which this command is accepted.
2. E + 1 of the previously accepted command, regardless of its type.
3. The completion time of every command that this command shall wait for according to Table 12-1.
4. The time at which the execution unit has a free slot. If this command is the i-th command of its type, then for LOAD and STORE, this is the completion time of the (i − 2)-th command of that type; for MATMUL, it is calculated from the (i − 3)-th MATMUL as its start time + max(its ROWS, 4). Only accepted commands are numbered.

Symbols:

- n is the current MATMUL and m is the previous MATMUL. start(n) is the start time of n, E(n) is the earliest issue time of n, and ROWS(m) is the number of rows of m.
- k is the number of rows with a bank conflict: the rows of A for m that are in the same scratchpad bank as the weights of n. When the banks are completely different, k = 0; when everything is in the same bank, k = ROWS(m). This k is not the index k in Section 11.1.
- When there is no previous MATMUL, only the E(n) term of the max( ) in tr2a and tr2b remains, and k = 0.
- **Back-to-back condition:** E(n) is early enough that it does not affect the limit on start(n). For n with WLOAD = 1, the condition is E(n) ≤ start(m) − 6; for n with WLOAD = 0, it is E(n) ≤ start(m) + max(ROWS(m), 4) − 6.

<!-- page -->

### 14.2 Timing limits

**tr1** LOAD latency, from the starting point to done: ≤ ROWS + 8 cycles;\
DIM = 16, ROWS = 16: ≤ 24 cycles;\
DIM = 64, ROWS = 64: ≤ 72 cycles.

- The starting point is the latest of three times: E, the completion of the previous LOAD, and the time at which the first beat of this LOAD has `s_axis_tvalid_i` = 1.
- Preconditions: from the first beat to the last beat of this LOAD, `s_axis_tvalid_i` is always 1, and there is no scratchpad bank conflict with a MATMUL.

**tr2a** MATMUL start, when n has WLOAD = 1: start(n) ≤ max( start(m) + DIM, E(n) + DIM + 6 ) + k;\
DIM = 16: start(n) ≤ max( start(m) + 16, E(n) + 22 ) + k;\
DIM = 64: start(n) ≤ max( start(m) + 64, E(n) + 70 ) + k.

**tr2b** MATMUL start, when n has WLOAD = 0: start(n) ≤ max( start(m) + max(ROWS(m), 4), E(n) + 6 );\
DIM = 16, ROWS(m) = 16: start(n) ≤ max( start(m) + 16, E(n) + 6 );\
DIM = 64, ROWS(m) = 64: start(n) ≤ max( start(m) + 64, E(n) + 6 ).

**tr3** MATMUL latency, from start to done: ≤ 2 × DIM − 2 + ROWS + 14 cycles;\
DIM = 16, ROWS = 16: ≤ 60 cycles; ROWS = 1: ≤ 45 cycles;\
DIM = 64, ROWS = 64: ≤ 204 cycles; ROWS = 1: ≤ 141 cycles.

**tr4** STORE latency, from the starting point to done: ≤ number of beats + 12 cycles;\
DIM = 16, ROWS = 16: INT8 ≤ 28 cycles, INT32 ≤ 76 cycles;\
DIM = 64, ROWS = 64: INT8 ≤ 76 cycles, INT32 ≤ 268 cycles.

- Number of beats: INT8 is ROWS, INT32 is 4 × ROWS.
- The starting point is the later of two times: E, and the completion of the previous STORE.
- Preconditions: `m_axis_tready_i` is always 1, and there is no accumulator bank conflict with a MATMUL that has ACCUM = 1.

**tr5** MATMUL read rate: for ROWS consecutive cycles, beginning with the cycle of the start event, one row of A is read per cycle, and the reads shall not be interrupted;\
DIM = 16, ROWS = 16: 16 consecutive cycles;\
DIM = 64, ROWS = 64: 64 consecutive cycles.

**tr6** Concurrency: when LOAD, MATMUL, and STORE execute at the same time using different banks, the limits of tr1 to tr5 increase by 0 cycles;\
DIM = 16: increase of 0 cycles;\
DIM = 64: increase of 0 cycles.

**tr7** Release latency: the release time of command i ≤ max( done(i) + 2, release(i−1) + 1 ), where i−1 is the previously accepted command; if there is none, that term is not considered;\
DIM = 16: ≤ 2 cycles after done if the previous command has already been released;\
DIM = 64: ≤ 2 cycles after done if the previous command has already been released.

**tr8** Register update: the effect of a write to `CMD_PUSH` or `ERROR` shall be visible to the 1st APB transfer after the write;\
DIM = 16: the 1st transfer (an immediately following transfer completes 2 cycles after the write completes);\
DIM = 64: the 1st transfer (an immediately following transfer completes 2 cycles after the write completes).

- After a write to `CMD_PUSH`, the next read shall return the new `FREE` and `ERROR`, and the next write to `CMD_PUSH` shall also be checked against the new values.
- After 1 is written to clear `ERROR`, a command submitted immediately afterwards is no longer rejected because of the previous error.

<!-- page -->

### 14.3 Supplementary notes

NOTE: Everything in this section is derived from the preceding requirements and adds no new ones.

- **tr1 at the maximum ROWS:** DIM = 16, ROWS = 2048: ≤ 2056 cycles; DIM = 64, ROWS = 8192: ≤ 8200 cycles.
- **Bank conflicts in tr2a:** When n meets the back-to-back condition, the interval with k = 0 is DIM; when A and the weights are entirely in the same bank and ROWS(m) = DIM, the interval is 2 × DIM (DIM = 16: 32; DIM = 64: 128).
- **Interval in tr2b:** DIM = 16: 4 to 16 cycles; DIM = 64: 4 to 64 cycles; determined by ROWS(m).
- **When the back-to-back condition is not met:** If the queue is full, commands arrive slowly over APB, or the command waits for another command, E(n) becomes later and the limit increases accordingly. tr2a and tr2b therefore need no precondition such as "the queue is not full".
- Submitting one command requires 1 to 3 register writes of 2 cycles each, for a total of at most 6 cycles.

**Total time of a sequence of MATMUL commands (the sum of tr2a, tr2b, and tr3):** When the first has WLOAD = 1, all the others meet the back-to-back condition, and k = 0, the time from E of the first to the completion of the last ≤ DIM + sum of the intervals + (2 × DIM − 2 + ROWS of the last) + 20 cycles.

Table 14-2. Total time for one MATMUL only, WLOAD = 1

| DIM | ROWS | Calculation | Limit (cycles) |
|---|---|---|---|
| 16 | 16 | 16 + (30 + 16) + 20 | 82 |
| 16 | 1 | 16 + (30 + 1) + 20 | 67 |
| 64 | 64 | 64 + (126 + 64) + 20 | 274 |
| 64 | 1 | 64 + (126 + 1) + 20 | 211 |

### 14.4 Example of calculating the limits

DIM = 16. All three MATMUL commands have ROWS = 16 and WLOAD = 1, A and the weights are in different banks (k = 0), and there are no dependencies between the commands. Every command is assumed to complete exactly at its limit. As a result, the 2nd command meets the back-to-back condition and the interval is 16; the 3rd is submitted too late, so E determines its limit.

Table 14-3. Example, calculation of the limits

| Command | Accepted | E | Start limit | Done limit |
|---|---|---|---|---|
| 1st | 100 | 100 | 100 + 22 = 122 | 122 + 60 = 182 |
| 2nd | 106 | 106 | max( 122 + 16, 106 + 22 ) = 138 | 138 + 60 = 198 |
| 3rd | 160 | 160 | max( 138 + 16, 160 + 22 ) = 182 | 182 + 60 = 242 |

![Figure 14-1. Two overlapping MATMUL commands, DIM = 16](figures/fig4_matmul_timing_en.svg)

## 15 Stalls and back-pressure

### 15.1 Behavior

Table 15-1. Stall behavior

| Situation | Required behavior |
|---|---|
| Input data does not arrive | LOAD waits. Issued commands that are independent of it continue to execute |
| LOAD waits because of a bank conflict, or there is no LOAD to execute | After the 2 entries of the input buffer are full, `s_axis_tready_o` = 0 |
| `m_axis_tready_i` = 0 | When there is no bank conflict (Table 10-2), STORE stops reading the accumulator only when there is no space to store more rows; rows that have been read but not yet sent count as occupied space. Data already read shall be retained. Issued MATMUL commands continue to execute |
| The command queue is full | New commands are rejected and `QUEUE_FULL` is set to 1; APB does not wait |

NOTE: While the output is stalled, the STORE unit holds at most 2 commands. The 3rd STORE cannot be issued, and all commands after it also wait. When there are only 2 STORE commands ahead, later unrelated MATMUL commands can execute as usual.

### 15.2 Output buffer requirements

- **obuf1** While `m_axis_tready_i` = 0, every row that has been read from the accumulator but not yet sent shall be stored and shall not be lost or duplicated.
- **obuf2** When `m_axis_tready_i` is always 1 and there is no bank conflict, the output shall send one beat per cycle from the first beat to the last beat of a STORE and meet tr4 (for DIM = 4, tr4 does not apply).
- NOTE: The buffer depth is implementation-defined. If the delay from the accumulator read to the output is about 5 cycles, a buffer with only 2 entries causes bubbles in the output (cycles without data) and does not meet tr4; 5 or more entries are sufficient.
- NOTE: While the output is stalled, a MATMUL can still read the same accumulator bank, so the SRAM output cannot be relied on to hold the data.

## 16 Verification requirements

### 16.1 What to compare and when

Expected values come from a reference model that is developed independently of the RTL. The reference model executes the accepted commands one at a time, in the order of acceptance, and has no concept of cycles (it is untimed). Its arithmetic results shall also be compared with those of an independently written 64-bit integer matrix multiplication program; the two share no code.

Table 16-1. Comparison points

| Compared item | When |
|---|---|
| `m_axis_tdata_o` | Compared byte by byte at each beat transfer |
| All 12 fields of `CMD_SP`, `CMD_ACC`, and `CMD_PUSH` | At each read-back |
| All 5 fields of `ERROR` | Read back after each command submission and after each clear |
| `FREE` field of `STATUS` | When all commands have completed; or when the oldest command is waiting for input data or for `m_axis_tready_i`, no other command can continue, and `FREE` no longer changes |
| `prdata_o`, `pslverr_o` | `prdata_o` on every read, with `FREE` compared only at the times given in the row above; `pslverr_o` on every APB transfer |
| Reset during execution | Only beats transferred before the reset are compared; after that, the DUT and the reference model restart, and every row that is used is loaded again |

- The 5 registers have 18 fields in total, all of which shall be compared.
- Cycle counts are not compared with the reference model; they shall be checked separately using the formulas in Chapter 14.
- Random tests use at least 32 seeds, and each MATMUL has random `INT4`, `W4`, and `WHI` values, each 0 or 1. `FREE` is read before each command is submitted, and the command is submitted only if the value read is greater than 0. `QUEUE_FULL` is compared only in directed tests.

`arch-explore/` contains results that have already been compared with the RTL of Gemmini (an open-source systolic array generator from UC Berkeley), and the results of the reference model shall match them byte by byte. This match covers only these cases and does not imply full equivalence with Gemmini. All of these cases are in INT8 mode; for INT4 mode and W4 mode, there are no Gemmini results to compare with, so the results are compared only with the 64-bit integer matrix multiplication program.

Known difference: when the absolute value of an accumulator element exceeds 16777216 (2 to the power of 24), the INT8 result can differ from Gemmini, because Gemmini converts it to float32 before requantization. For example, with SHIFT = 18 and x = 29229055, this specification gives 111 and Gemmini gives 112. In this case Section 11.3 takes precedence.

Table 16-2. Reference cases compared with Gemmini RTL results

| DIM | Output | M×K×N and SHIFT |
|---|---|---|
| 16 | INT32 | 16×16×16, 32×32×32, 64×64×64, 64×256×64, 8×8×32 |
| 16 | INT8 | 8×1024×128 (SHIFT = 12), 32×640×128 (SHIFT = 11) |
| 16 | INT8, the two matrix multiplications of attention | 4×64×256, 4×256×64 (SHIFT is 10 for both) |
| 64 | INT32 | 64×64×64, 1×256×256, 128×1024×64 |
| 64 | INT8 | 32×4096×448 (SHIFT = 13), 128×2560×512 (SHIFT = 12) |

### 16.2 Required test cases

Table 16-3. Shapes and values

| Category | Cases |
|---|---|
| Shapes | ROWS = 1, 3, 4, DIM−1, DIM; K and N smaller than one tile; M, K, and N each equal to 1 in separate cases, and all three equal to 1 at the same time |
| Addresses | Range ending exactly at the last row; range ending 1 row past it; ranges of A, weights, LOAD, and STORE that span banks |
| MAC | All elements of A and B are −128 |
| INT4 all −8 | INT4 mode, all elements of A and B are −8, K = 2 × DIM |
| INT4 signs | In A and in the weights, the low 4 bits and the high 4 bits each take positive and negative values, including low positive with high negative and low negative with high positive |
| INT4 K | K spanning 2 or more weight tiles; K odd; K less than 2 × DIM |
| W4 A and weights | W4 mode; A takes 256 values and the weights take 16 values, with every combination once in the low 4 bits and once in the high 4 bits |
| W4 K | K is 1; K less than DIM; K greater than DIM and less than 2 × DIM; K spanning 2 or more weight tiles |
| INT32 overflow | Both the positive and the negative direction, once each in INT8 mode, INT4 mode, and W4 mode; W4 mode includes WHI = 0 and WHI = 1 |
| Requantization | SHIFT = 0, 1, 31; exact half with odd and even quotients, positive and negative; t = 127, 128, −128, −129 |

Table 16-4. Commands and protocol

| Category | Cases |
|---|---|
| Commands | Overwrite then accumulate; accumulate then overwrite; 2 or more consecutive commands with WLOAD = 0; consecutive accumulation with ROWS = 1 and the same ACC_ADDR; partially overlapping ACC_ADDR ranges |
| INT8 and INT4 interleaved | INT8 mode and INT4 mode MATMUL commands alternating back-to-back, once with WLOAD = 1 and once with WLOAD = 0 |
| `INT4` change | MATMUL commands with WLOAD = 0 in which `INT4` changes from 0 to 1 and from 1 to 0; every result follows the `INT4` value of the current command |
| W4 interleaved | W4 mode MATMUL commands alternating back-to-back with INT8 mode and INT4 mode ones, also alternating between WHI = 0 and WHI = 1, once with WLOAD = 1 and once with WLOAD = 0 |
| `W4` or `WHI` change | MATMUL commands with WLOAD = 0 in which `INT4`, `W4`, and `WHI` take all 8 combinations with the same weight bytes; every result follows the fields of the current command; with W4 = 1, `INT4` does not affect the result, and with W4 = 0, `WHI` does not affect the result |
| `INT4`, `W4`, and `WHI` ignored | LOAD and STORE with these three fields at 1; the data is the same as when all of them are 0, and `ERROR` is 0 |
| Legal ranges with INT4 = 1 and W4 = 1 | All three command types use INT4 = 1, and then all use W4 = 1, once with WHI = 0 and once with WHI = 1: accepted when ROWS and the addresses are exactly equal to the limits; 1 row beyond, the error is `BAD_ROWS` or `BAD_ADDR`; after reset, when the first MATMUL has WLOAD = 0, the error is `NO_WEIGHT` |
| Dependencies | Every entry in Table 12-1 where the new command shall wait: one case overlapping by exactly 1 row and one case exactly adjacent without overlap. The entries that involve the weights are repeated once with INT4 = 1 and once with W4 = 1 |
| Queue | 0, 1, 11, and 12 entries occupied. Submit 12 LOAD commands without supplying data; the 13th command shall be rejected |
| Errors | Every kind of ERROR; when two error conditions are true for the same command at the same time, only the first one in Table 9-3 is recorded; all commands submitted after the error and before the clear are rejected; operation can continue after the clear |
| Rejected LOAD | With 2 beats already received in the input buffer, the LOAD is rejected; after correction, the remaining data is sent and the result is correct |
| Stalls | `s_axis_tvalid_i` (in compliance with axis2) and `m_axis_tready_i` each deasserted at random; `m_axis_tready_i` is 0 for a long time, with 2 and with 3 STORE commands ahead |
| Beats received in advance | With no LOAD, send 2 beats; both shall be received, after which `s_axis_tready_o` becomes 0; then submit a LOAD and check that the data is correct (axis6) |
| Reads while the output is stalled | When `m_axis_tready_i` becomes 0 while the output buffer still has space, STORE shall continue to read the accumulator until there is no space to store more rows (Table 15-1) |
| Reset | Reset in the middle of each of the three command types; repeating the commands afterwards shall give correct results |
| Reset deassertion time | `rst_n_i`: within one `clk_i` period, at least 4 different points of deassertion, including immediately before and immediately after a rising edge |
| First transfer after reset | At the 5th rising edge, start an APB transfer and transfer the first input beat; both shall succeed (rst2, rst3) |
| APB | Nonexistent address; unaligned address; `pstrb_i` not 0xF, one case with an existing address and one with a nonexistent address; read-back immediately after a write |
| Parameters | Functionality shall be verified for DIM = 4, 16, 64; the values 3, 5, 10, 15, 40, 65 shall fail at elaboration |

### 16.3 Bug injection

Bug injection confirms that the checkers can detect errors. Each item shall make at least one test FAIL, and the RTL without injected bugs shall PASS all tests.

Table 16-5. Injected functional errors

| Injected bug | Test cases expected to FAIL |
|---|---|
| Exact half rounded toward positive infinity | Requantization, exact half |
| Exact half rounded away from 0 | Requantization, exact half |
| Rounding not applied (c always 0) | Requantization |
| Lower saturation limit written as −127 | Requantization, t ≤ −128 |
| `SUM_W` 1 bit too narrow | All elements of A and B are −128 |
| Accumulator changed to saturate | INT32 overflow |
| Weight row order reversed | INT32 output |
| Wrong order of the four INT32 beats | INT32 output |
| Weight swap still performed when WLOAD = 0 | 2 or more consecutive commands with WLOAD = 0 |
| `ACCUM` ignored | Overwrite then accumulate, accumulate then overwrite |
| In INT4 mode, in only one of A or the weights, high 4 bits and low 4 bits swapped | INT4 signs |
| In INT4 mode, low 4 bits treated as unsigned | INT4 signs |
| `INT4` ignored, with INT8 mode always used | INT4 all −8, INT4 signs |
| With WLOAD = 0, the `INT4` value of the command that loaded the weights is reused | `INT4` change |
| In INT4 mode, only 8 bits kept for the sum of the two products | INT4 all −8 |
| In W4 mode, the low 4 bits and the high 4 bits selected the wrong way round; `WHI` ignored | W4 A and weights, `W4` or `WHI` change |
| In W4 mode, weights treated as unsigned, once for the low 4 bits and once for the high 4 bits | W4 A and weights |
| In W4 mode, A uses only its low 4 bits | W4 A and weights |
| `W4` ignored; with W4 = 1, `INT4` still used; with W4 = 0, `WHI` still used | `W4` or `WHI` change |
| With WLOAD = 0, the `W4` or `WHI` value of the command that loaded the weights is reused | `W4` or `WHI` change |
| LOAD or STORE uses `INT4`, `W4`, or `WHI` | `INT4`, `W4`, and `WHI` ignored |
| With INT4 = 1 or W4 = 1, the limit of ROWS or the addresses changed to two times or half the correct value, or `NO_WEIGHT` not checked | Legal ranges with INT4 = 1 and W4 = 1 |

Table 16-6. Injected control and timing errors

| Injected bug | Test cases expected to FAIL |
|---|---|
| Dependency not checked, once for each entry in Table 12-1 | Dependency cases combined with stalls |
| With INT4 = 1 or W4 = 1, the weight range compared in the dependency check changed to half the correct value | Dependency cases combined with stalls |
| `MIN_GAP` changed to 1; accumulator written 1 cycle late | ROWS = 1 to 4, consecutive accumulation with the same ACC_ADDR |
| One beat lost or duplicated during a stall; `tdata` changes while waiting | Stall cases, stream protocol checks |
| Queue entry released at issue; queue depth of 11 or 13 | 12 LOAD commands without data |
| Wrong priority order in `ERROR`; commands still accepted after an error | Error cases |
| After a write to `CMD_PUSH`, `FREE` or `ERROR` updated 1 transfer late | Read-back immediately after a write (tr8) |
| Next weight tile not preloaded during computation; MATMUL unit holds only 1 waiting command; weight preloading counted as complete only when the data is read back | tr2a |
| 12 more cycles from the array to the accumulator | tr3 |
| Output buffer with only 2 entries | tr4 |
| With no LOAD, only 1 beat received and `s_axis_tready_o` set to 0 | Beats received in advance |
| When `m_axis_tready_i` becomes 0, STORE stops reading the accumulator immediately | Reads while the output is stalled |
| LOAD given priority over reading A | tr5 |
| Three command types unable to execute at the same time | tr6 |
| `INT4`, `W4`, or `WHI` not passed along with A stage by stage; all PEs in the array directly use the value of the latest MATMUL | INT8 and INT4 interleaved, W4 interleaved |

- NOTE: The items in Table 16-6 that depend on cycles, including the last item, can be verified only in RTL, because the reference model has no cycles.
- NOTE: In INT4 mode, when the swap is applied to both A and the weights, the result is the same as without it, so only one of them is swapped.

### 16.4 Timing measurement

- For tr1 to tr5 and tr7, a testbench monitor records the events in Table 14-1 and calculates E and the limits as defined in Section 14.1; every command shall be checked.
- For tr6, a test case executes the three command types at the same time, each using different banks, and tr1 to tr5 are then checked. For tr8, immediately consecutive APB transfers are used.
- To measure intervals with ROWS smaller than 6, one LOAD is submitted first without its data, 11 dependent MATMUL commands are queued behind it, and the data is then supplied, so that every MATMUL meets the back-to-back condition.
- For DIM = 64, a run of 40 MATMUL commands with WLOAD = 0 shall be tested, once each with ROWS = 4 and 13.
- The total time can also be confirmed without internal signals: place a STORE after the last MATMUL; the time from E of the first MATMUL to the last beat shall not exceed the total time in Section 14.3 plus tr4.

## 17 Programming guide

This chapter is for software and testbench developers and adds no new hardware requirements.

### 17.1 Tiling

- This section describes INT8 mode. INT4 mode and W4 mode differ in the tiling along K and in the packing, and W4 mode also differs in the use of `WLOAD`; see Sections 17.5 and 17.6.
- Along K, split the matrices into tiles of size `DIM`; each weight tile is `DIM` rows × `DIM` columns of B. For the same group of output rows, the first tile along K uses ACCUM = 0 and the later tiles use ACCUM = 1.
- When K is less than `DIM`, fill the unused columns of A and the unused weight rows with 0. When N is less than `DIM`, fill the unused weight columns with 0.
- When M is greater than `DIM`, submit several MATMUL commands in succession with the same weight tile: the first with WLOAD = 1 and the rest with WLOAD = 0.
- When N is greater than `DIM`, split it into tiles of `DIM` columns and compute each tile separately. When K is greater than `DIM`, A also needs to be split along K: each scratchpad row of A holds only the `DIM` columns of the current tile.
- The recommended loop order, from outermost to innermost, is: each tile along N, each tile along K, and each group of `DIM` rows along M. The innermost loop submits one MATMUL per iteration: the first iteration along M uses WLOAD = 1 and the rest use WLOAD = 0; the first tile along K uses ACCUM = 0 and the rest use ACCUM = 1. After all tiles along K have been submitted, submit the STORE.
- The number of rows held in the accumulator at the same time shall not exceed `ACC_ROWS`. When M exceeds this number of rows, the work needs to be split into several passes.

### 17.2 Error handling

- **Checking each command:** Read `ERROR` once after each command, at a cost of 2 cycles. On an error, clear `ERROR`, correct the command, and submit it again.
- **Checking a whole sequence:** Read `ERROR` only after the whole sequence has been submitted. On an error, software cannot tell which command was rejected first, so the only option is to reset and start over.
- After a rejected LOAD is corrected, the data shall resume from the first beat that has not yet been received; it shall not be sent again from the beginning. The only way to discard data already received is a reset.

### 17.3 Complete example

DIM = 16, computing the example in Section 11.4. The weights start at scratchpad row 512 (bank 1), A starts at scratchpad row 0 (bank 0), and the result starts at accumulator row 0.

Table 17-1. Register writes

| Order | Command | CMD_SP | CMD_ACC | CMD_PUSH |
|---|---|---|---|---|
| 1 | LOAD, 16 weight rows | 0x200 | 0x0 | 0x100001 |
| 2 | LOAD, 2 rows of A | 0x0 | 0x0 | 0x20001 |
| 3 | MATMUL, WLOAD = 1, ACCUM = 0 | 0x2000000 | 0x0 | 0x20006 |
| 4 | STORE, INT8, SHIFT = 3 | 0x2000000 | 0x0 | 0x20303 |
| 5 | MATMUL, WLOAD = 0, ACCUM = 1 | 0x2000000 | 0x0 | 0x2000A |
| 6 | STORE, INT32 | 0x2000000 | 0x0 | 0x20013 |

- Registers whose values do not change need not be rewritten. Commands 4 and 6 ignore `CMD_SP`.
- The input is 18 beats in total: one beat for each of rows 0 to 2 of B, 13 beats of 0, and then the 2 rows of A. Row 0 of B, [10, −3], is `tdata`[15:0] = 0xFD0A, and the remaining bits are 0.

Table 17-2. Expected output; all bits not listed are 0

| Beat | Command and contents | Values | Lower bits of `tdata` |
|---|---|---|---|
| 1 | Command 4, row 0 | −2, −1 | [15:0] = 0xFFFE |
| 2 | Command 4, row 1 | 91, −128 | [15:0] = 0x805B |
| 3 | Command 6, row 0, beat 0 | −32, −22 | [63:0] = 0xFFFFFFEAFFFFFFE0 |
| 4 to 6 | Command 6, row 0, beats 1 to 3 | 0 | All 0 |
| 7 | Command 6, row 1, beat 0 | 1456, −2534 | [63:0] = 0xFFFFF61A000005B0 |
| 8 to 10 | Command 6, row 1, beats 1 to 3 | 0 | All 0 |

<!-- page -->

### 17.4 Command submission sequence

- Before submitting each command, read `STATUS`, and write `CMD_PUSH` only when `FREE` is greater than 0. Any command submitted when `FREE` = 0 is rejected, and all later commands are also rejected until `ERROR` is cleared (Section 9.4).
- Input data, output data, and command submission shall proceed independently of each other (axis7 in Section 6.3).
- When `FREE` = 12, all accepted commands have completed and all output data has been transferred (Section 8.5).

### 17.5 INT4 tiling and packing

- Along K, split the matrices into tiles of size 2 × DIM; each weight tile is 2 × DIM rows × `DIM` columns of B. The tiling along M and N, `WLOAD`, `ACCUM`, and the loop order are all the same as in Section 17.1.
- When the last tile is smaller than 2 × DIM, pad the extra columns of A and the extra rows of B with 0, and then pack them. When K is odd, the last element of A and of the weights is in the low 4 bits, and the high 4 bits are 0 in both.
- Example: With DIM = 16 and K = 33, there are 2 tiles, and the 2nd tile has only 1 element, which is in the byte of column 0, in the low 4 bits. INT8 mode needs 3 tiles.
- Packing formula: `byte = (lo & 0xF) | ((hi & 0xF) << 4)`.
- When packing A, for the byte at row i, column k, lo is A[i][2k] of this tile and hi is A[i][2k+1].
- When packing the weight tile, for the byte at row k, column j, lo is B[2k][j] of this tile and hi is B[2k+1][j].
- The register writes for LOAD and STORE are unchanged, and `INT4` can simply be 0. `INT4` has to be set to 1 only in the `CMD_PUSH` write of a MATMUL, with `W4` set to 0. For the example in Section 11.7, with WLOAD = 1, ACCUM = 0, ROWS = 2, and INT4 = 1, `CMD_PUSH` is 0x20026.
- When INT4 results are needed, software processes the INT8 output (Section 1.2).

### 17.6 W4 tiling and packing

- A is INT8. Its tiling is the same as in Section 17.1: it is split along K into tiles of `DIM` each, and no packing is needed.
- B is split along K into weight tiles of 2 × DIM each, and a tile with fewer rows is padded with 0. When the byte at row k, column j of the weight tile is packed, lo is B[k][j] of this tile and hi is B[DIM+k][j], and the formula is the same as in Section 17.5.
- Even tiles of A use WHI = 0 and odd tiles use WHI = 1; tiles are numbered from 0. For each weight tile, only the first MATMUL uses WLOAD = 1; the other MATMUL commands of the same tile, including those that change to WHI = 1, all use WLOAD = 0.
- For the same group of output rows, in A only tile 0 uses ACCUM = 0; every other tile uses ACCUM = 1, including the one that uses the same weight tile with WHI = 1. The loop order is the same as in Section 17.1, where each tile along K means each tile of A.
- The register writes for LOAD and STORE are unchanged. `W4` has to be set to 1 only in the `CMD_PUSH` write of a MATMUL.
- INT4 mode and W4 mode pack the weights differently, so they cannot share the same packed weights.
- Example: With DIM = 16 and K = 40, A is split into 3 tiles and B into 2 weight tiles; the 2nd tile uses only WHI = 0. In INT8 mode, 3 weight tiles have to be loaded.
- NOTE: The weight storage and the number of weight loads are about half those of INT8 mode, and the number of multiply-accumulate operations is the same as in INT8 mode. There is a speedup only when loading weights is the bottleneck, for example for matrices with a very small M.

## Appendix A Sources of numbers

Paths are relative to the root directory of this repository. **Design choice** means a value chosen in this specification, with no measurement behind it. **Formula** means that the value can be recalculated from this document.

Table A-1. Decisions and measured values

| Number | Type | Source or reason |
|---|---|---|
| DIM = 16, 64 | Project decision | `project-plan.md` D18, D25 |
| Weights held in the array (weight-stationary, WS) | Project decision | `npu-core/project-plan.md` Section 2; `arch-explore/arch-params/arch_spec.csv`, where `dataflow` is WS |
| Single-port scratchpad SRAM | Project decision | `project-plan.md` D24 |
| Command queue of 12 entries, occupied from acceptance to in-order release | Project decision | `project-plan.md` D19, D26 |
| Scale factor limited to 2 to the power of −SHIFT, SHIFT 0 to 31, round-half-even | Project decision | `project-plan.md` D26 |
| DIM = 64 capacities of 512 and 256 KiB | Model result | `arch-explore/arch-params/arch_spec.csv`, `spad_kib_per_array` and `acc_kib_per_array` |
| DIM = 16 capacities of 32 and 16 KiB | Scaled down proportionally | `arch-explore/rtl-multi/ArchExploreMultiConfigs.scala`, `sp_capacity` and `acc_capacity` |
| 4 and 2 banks | Same as Gemmini | `project-plan.md` Section 3.6, on the RTL configuration |
| MATMUL limited to at most `DIM` rows | Same as Gemmini | `arch_spec.csv`, `max_rows_per_command` |
| `SUM_W` of 22 bits for DIM = 64 | Formula | `arch_spec.csv`, `pe_accumulator_bits` |
| Intervals of DIM and max(ROWS, 4) | Gemmini RTL | `project-plan.md` Section 3.5, on which times in the model change |
| Array traversal, 2 × DIM − 2 + ROWS | Formula, consistent with RTL | `arch-explore/rtl-scale/README.md`, MatMul measurement notes; `matmul_first_load.csv` |
| A and the weights can both be INT4, selected by the `CMD_PUSH` field `INT4` | Project decision | `npu-core/project-plan.md` Section 6 |
| INT8 A can be used with INT4 weights, selected by the `CMD_PUSH` field `W4`; each PE performs one multiply-accumulate operation per cycle | Project decision | `npu-core/project-plan.md` Section 7 |
| Definition of when the scratchpad accepts a request; weights not read in `IDLE` | Project decision | `npu-core/project-plan.md` Section 6 |
| 1000 MHz | Assumed value; no synthesis has been run | `arch_spec.csv`, `clock_ghz` |

Table A-2. Design choices

| Number or rule | Reason |
|---|---|
| DIM can also be 4 | Only 16 PEs, so verification and EDA flow checks are faster |
| INT32 accumulation wraps | No saturation logic is needed; overflow does not occur in INT8 mode with K ≤ 131071, in INT4 mode with K ≤ 33554431, and in W4 mode with K ≤ 2097151 |
| 1R1W accumulator SRAM | Accumulation needs to read one row and write one row per cycle |
| tr2a and tr2b: 6; tr3: 14 | Fixed delays of command issue, the PE array pipeline, and the accumulator read-modify-write; they do not grow with DIM |
| tr1: 8; tr4: 12; tr7: 2 | Fixed delays of issue, SRAM read, requantization, and output, including margin |
| `DIM` bytes per beat | The scratchpad can write only one row per cycle |
| With INT4, one byte holds two elements, with the lower-numbered element in the low 4 bits | The interfaces, memories, and dependencies do not have to change; the order is consistent with little-endian |
| `INT4`, `W4`, and `WHI` are set by each MATMUL; the PEs store the raw bytes | Weight preloading does not have to know whether the data is INT8 or INT4; the three modes can run back-to-back |
| Two multiply-accumulate operations are performed only when A and the weights are both INT4 | Per cycle, one PE has only one byte of A and one byte of weights; two multiply-accumulate operations are possible only when both are INT4 |
| In W4 mode, one byte holds two elements that are `DIM` rows apart | The order of A is the same as in INT8 mode; the same weight tile can be used for the next computation by selecting the other half with `WHI`, so it does not have to be loaded again |
| Address and ROWS fields of 16 bits | Sufficient for the 8192 rows of DIM = 64 |
| Address block of 4096 bytes, `paddr_i` of 12 bits | Common APB block size |
| Nonexistent addresses read as 0 without an error | Simple logic; the cost is that the bus reports no error when software writes to a wrong address |
| rst1: 4 cycles; rst2: 4 rising edges | The internal synchronizer has 2 stages; the value is doubled for margin |
| rst3: the 5th rising edge | The 2-stage synchronizer uses 2 rising edges, 1 more if the deassertion is too close to a rising edge, and the output register of `s_axis_tready_o` uses 1 more, 4 in total |
| Input buffer of 2 entries | When valid and ready are both registered outputs, receiving one beat per cycle requires at least 2 entries |
| 1 or 2 extra commands held in each unit | The next command can start immediately when the previous one ends |
| Reads have priority over LOAD writes | The array does not stall after it starts computing; tr5 depends on this |
| In-order issue, in-order release | Simple control; when the oldest command is stalled, `FREE` is determined only by the order of acceptance and can be compared with the reference model |
| No record of which command caused an error | No added hardware; see Section 17.2 for the software procedure |
| Each LOAD should transfer at most about 8 × DIM rows | When a LOAD is too long, later MATMUL commands that have already completed keep occupying the queue. This is only a recommended value |
| Output delay of about 5 cycles, buffer of 5 or more entries | The 5 cycles from the accumulator read to the output is an estimate. When the output is stalled, the buffer needs to hold all rows read during this time |
| At least 32 seeds for random tests | Amount of verification; no measurement behind it |
| Test of 40 MATMUL commands, ROWS = 4 and 13 | 40 is far more than the 12 queue entries. For DIM = 64, ROWS = 4 makes the array wait for the queue, and 13 is approximately the smallest number of rows that needs no wait (estimate) |

Copyright (c) 2026 Arvinsa. Released under the MIT License. The Arvinsa name and logo are not covered by the license.
