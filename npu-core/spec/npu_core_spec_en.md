# npu_core Specification

This version is a translation. If the two versions differ, the Chinese version `npu_core_spec.md` takes precedence.

| Item | Description |
|---|---|
| IP | `npu_core`; the top-level module is `npu_core_top` |
| Version | 1.0, 2026-12-28 |
| Function | Integer matrix multiplication C = A × B with INT8 inputs, INT32 accumulation, and INT8 or INT32 output |
| Parameter | `DIM`, array side length: 4, 16, 64; default 16 |
| Interfaces | APB4 (configuration and commands); AXI-Stream, one input and one output |

## 1 Overview

### 1.1 Features

- Computes C(M×N) = A(M×K) × B(K×N). A and B are signed INT8; accumulation uses signed INT32.
- B is the weight matrix. It is first loaded into the `DIM` × `DIM` array of PEs (processing elements, each performing one multiply-add) and held there; the rows of A are then fed in one by one.
- Software submits commands over APB. Data enters and leaves through two stream interfaces. There are only three commands: `LOAD`, `MATMUL`, and `STORE`.
- There are two internal memories: the scratchpad holds A and the weights, and the accumulator holds INT32 results.
- The command queue has 12 entries. The three kinds of command can overlap in execution.
- **Definition of the execution result:** The result shall equal the result of executing the commands one at a time in the order submitted. Overlapped execution affects timing only and shall not change the result.

### 1.2 Unsupported features

| Not supported | Alternative |
|---|---|
| Bias, input zero point | Software takes the INT32 output and adds the correction itself; the subsequent scaling is then also done by software |
| ReLU | On the INT8 output, software applies max(y, 0). The result is the same as applying ReLU before scaling, because the function in Section 11.3 is monotonically non-decreasing and maps input 0 to output 0 |
| Per-channel scale factors, output zero point | None. The scale factor can only be a negative power of 2 |
| TFLite rounding | None; see Section 11.3 for the rounding mode. TFLite INT8 models therefore cannot be run directly |
| Interrupt | Software polls the `STATUS` field `FREE` |
| Masking when the output has fewer than `DIM` columns | Software pads the extra columns with 0 and discards them after reception |
| Width conversion | When the data source is wider than one beat, external logic splits the data into beats |

### 1.3 Conventions

- **Shall** and **shall not** state requirements, and every one of them needs to be verified. **Should** (recommendation) and **NOTE** (explanation) are not requirements.
- Matrix dimensions are written in the order M, K, N. Rows and columns are numbered from 0.
- `DIM` is a parameter. Examples use two values, DIM = 16 and DIM = 64.
- x[h:l] denotes the part of x from bit h down to bit l. Signed numbers are in two's complement.
- `wrap(v, b)`: takes from v the least significant b bits and interprets them as a signed number of b bits.
- Hex digits are uppercase without zero padding, for example `0x1C`.
- The term cycle means the period of `clk_i`. Section 14.1 defines how cycles are counted.
- Appendix A gives the source of every number; numbers with no measurement or formula behind them are marked as design choices.

## 2 Architecture

### 2.1 Block diagram

![Figure 2-1. Components, showing units and containment only](figures/fig_components.svg)

![Figure 2-2. Top-level block diagram](figures/fig1_top_block_en.svg)

- **LOAD path:** `s_axis` → input buffer → write to the scratchpad.
- **MATMUL path:** scratchpad read of A and weight → PE array → add to the existing accumulator value, or overwrite it.
- **STORE path:** accumulator read → scale to INT8, or output INT32 directly → output buffer → `m_axis`.

<!-- page -->

### 2.2 Sub-modules

The module partitioning in the table below is a recommendation. The top-level name `npu_core_top` is a requirement.

Table 2-1. Modules

| Module | Description | Count |
|---|---|---|
| `npu_core_top` | Top level. Checks that `DIM` is legal | 1 |
| `npu_core_reset_sync` | Reset synchronizer: asynchronous assertion, synchronous release | 1 |
| `npu_core_csr` | APB, 5 registers, command legality check | 1 |
| `npu_core_cmd_queue` | 12 commands, dependency check, issue and release | 1 |
| `npu_core_load_ctrl` | Address counting for LOAD, input stream control | 1 |
| `npu_core_store_ctrl` | Address counting for STORE, output stream control | 1 |
| `npu_core_exec_fsm` | State machine of Chapter 13; read addresses for A and the weights | 1 |
| `npu_core_sp_bank` | One scratchpad bank, single-port SRAM | 4 |
| `npu_core_pe_array` | Input skew, `DIM` × `DIM` PEs, output alignment | 1 |
| `npu_core_acc_bank` | One accumulator bank, SRAM with one read port and one write port | 2 |
| `npu_core_acc_ctrl` | Accumulator read, add, and write | 1 |
| `npu_core_requant` | `DIM` lanes, each performing shift, rounding, and saturation | 1 |
| `npu_core_in_buf` | Input buffer, 2 entries | 1 |
| `npu_core_out_buf` | Output buffer; see Section 15.2 for its requirements | 1 |

- The PEs and the scaling lanes are written inside generate loops of their parent modules and are not split into separate modules.
- DIM = 16 has 256 PEs and 16 lanes; DIM = 64 has 4096 PEs and 64 lanes.

<!-- page -->

### 2.3 PE array and weight registers

![Figure 2-3. PE array and one PE](figures/fig2_pe_array_en.svg)

- NOTE: A moves from left to right and partial sums move from top to bottom, and each PE passed adds a delay of 1 cycle; the multiplier pipeline adds a further fixed delay. In A, column k therefore has to be delayed by k cycles before it is fed in, and the partial sum of column j has to be delayed by DIM − 1 − j cycles, so that all results of one row are output at the same time.
- Each PE has two weight registers: one is used for computation while the other receives the next weight block. The next block can therefore be loaded at the same time as the current block is used in computation.
- When the MATMUL unit starts a command with WLOAD = 1, the two registers swap roles.
- The swap signal travels with the data, stage by stage to the right and downward, and does not have to wait for the previous command to leave the array.

## 3 Parameters

Table 3-1. Parameters

| Name | Type | Default | Allowed values | Description |
|---|---|---|---|---|
| `DIM` | natural | 16 | 4, 16, 64 | Side length of the PE array |

- `DIM` can only be 4, 16, or 64. The minimum is 4, the maximum is 64, and 16 is the only legal value in between.
- For any other value of `DIM`, elaboration shall fail with an error message that contains the word `DIM`. For example, 3, 5, 10, 15, 40, and 65 shall all fail.
- `npu_core_top` has only this one parameter. The constants in Chapter 4 are all derived from `DIM` and shall not be set from outside.
- DIM = 4 is used only to shorten functional verification and flow checks; the timing requirements in Chapter 14 do not apply to it. The functional requirements are exactly the same.

## 4 Derived constants

None of the constants in this chapter is a parameter, and none can be configured.

Table 4-1. Derived constants

| Name | Meaning | Formula | DIM = 4 | DIM = 16 | DIM = 64 |
|---|---|---|---|---|---|
| `QDEPTH` | Command queue entries | 12 | 12 | 12 | 12 |
| `ROW_W` | Bits in one INT8 row | 8 × DIM | 32 | 128 | 512 |
| `SP_BANKS` | Number of scratchpad banks | 4 | 4 | 4 | 4 |
| `SP_BANK_ROWS` | Rows in each scratchpad bank | 32 × DIM | 128 | 512 | 2048 |
| `SP_ROWS` | Total scratchpad rows | 128 × DIM | 512 | 2048 | 8192 |
| `ACC_BANKS` | Number of accumulator banks | 2 | 2 | 2 | 2 |
| `ACC_BANK_ROWS` | Rows in each accumulator bank | 8 × DIM | 32 | 128 | 512 |
| `ACC_ROWS` | Total accumulator rows | 16 × DIM | 64 | 256 | 1024 |
| `ACC_W` | Bits in one INT32 row | 32 × DIM | 128 | 512 | 2048 |
| `SUM_W` | Bits of the accumulation inside the array, signed | 16 + log2(DIM) | 18 | 20 | 22 |
| `MIN_GAP` | Minimum interval between the starts of two MATMUL commands, in cycles | 4 | 4 | 4 | 4 |

- The scratchpad capacity is DIM² ÷ 8 KiB: for DIM = 4, 16, and 64, it is 2, 32, and 512 KiB.
- The accumulator capacity is DIM² ÷ 16 KiB: for DIM = 4, 16, and 64, it is 1, 16, and 256 KiB.

## 5 Clock and reset

### 5.1 Clock

- There is only one clock, `clk_i`, supplied externally, with a target frequency of 1000 MHz. All logic uses the rising edge.
- 1000 MHz is an assumed value and has not yet been confirmed by synthesis results.
- All inputs and outputs are synchronous to `clk_i`, except the assertion of `rst_n_i`. There are no clock-domain crossings.

### 5.2 Reset

- `rst_n_i` is an active-low reset: it is asserted asynchronously and released internally after synchronization to `clk_i`.

The following two timing requirements are counted separately:

**rst1** Minimum reset assertion:\
Each time `rst_n_i` is asserted, it shall stay low for at least 4 `clk_i` cycles.

**rst2** Wait after reset release:\
After `rst_n_i` is released, for 4 `clk_i` cycles, external logic shall not start an APB or stream transfer.\
This is the wait before transfers start, not the reset width.

State after reset:

- All registers return to the reset values in Chapter 8.
- The command queue, input buffer, and output buffer are emptied, and all commands in progress are cancelled.
- The state machine of Chapter 13 returns to `IDLE`.
- The record that a MATMUL with WLOAD = 1 has been accepted is cleared (Section 9.4).
- The contents of the scratchpad, the accumulator, and the weights inside the PEs are **undefined**. Software shall not use any row that has not been written since reset.

## 6 Interface signal list

Widths are written as expressions of the parameter. For an output port, the reset value is the value while `rst_n_i` is asserted; input ports show "—".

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
| `pwrite_i` | in | 1 | 1 is write, 0 is read | — |
| `paddr_i` | in | 12 | Byte address | — |
| `pwdata_i` | in | 32 | Write data | — |
| `pstrb_i` | in | 4 | Write byte strobes; only 0xF is accepted | — |
| `prdata_o` | out | 32 | Read data, valid only in the ACCESS phase of a read | Undefined |
| `pready_o` | out | 1 | In the ACCESS phase, always 1 | 0 |
| `pslverr_o` | out | 1 | Error response, valid only in the ACCESS phase | 0 |

- **apb1** Each transfer has two phases, SETUP and ACCESS, for a total of 2 cycles; `pready_o` in the ACCESS phase is always 1, with no wait states.
- **apb2** When the address is not in the register map of Chapter 8, or `paddr_i`[1:0] is not 0: reads return 0, writes are ignored, and `pslverr_o` = 0.
- **apb3** When `pstrb_i` is not 0xF on a write: the write is ignored whatever the address, no command is submitted, and `pslverr_o` = 1. This rule takes priority over apb2 and apb4.
- **apb4** Writes to `STATUS` are ignored; an illegal command is recorded only in `ERROR`. In both cases `pslverr_o` is 0.
- **apb5** On a read, `pstrb_i` is ignored and `pslverr_o` = 0.
- **apb6** The effect of a write shall be visible to the next APB transfer. Section 14.2, tr8 gives the details; this rule also applies to DIM = 4.

<!-- page -->

### 6.3 AXI-Stream interface

Table 6-3. Input stream signals

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `s_axis_tdata_i` | in | `8*DIM` | One INT8 row; DIM = 16 is 128 bits, DIM = 64 is 512 bits | — |
| `s_axis_tvalid_i` | in | 1 | Input data valid | — |
| `s_axis_tready_o` | out | 1 | The input buffer has a free entry | 0 |

Table 6-4. Output stream signals

| Port | Direction | Width | Description | Reset value |
|---|---|---|---|---|
| `m_axis_tdata_o` | out | `8*DIM` | One INT8 row, or one quarter of an INT32 row | Undefined |
| `m_axis_tvalid_o` | out | 1 | Output data valid; `m_axis_tdata_o` is valid only when this signal is 1 | 0 |
| `m_axis_tready_i` | in | 1 | The receiver can accept data | — |

The rules are the same for both directions. Below, `tvalid`, `tready`, and `tdata` apply to both directions.

- **axis1** When `tvalid` and `tready` at a rising edge of `clk_i` are both 1, one data transfer takes place, called a beat.
- **axis2** Once `tvalid` is asserted, it shall not be deasserted until the beat has been transferred, and `tdata` shall not change either.
- **axis3** The sender shall not wait for `tready` to be 1 before asserting `tvalid`. The receiver can assert `tready` first, and can deassert it at any time.
- **axis4** Every beat is a full `DIM` bytes. There is no `tkeep` or `tlast`; the number of beats is determined by the `ROWS` field of the command. If the external side sends one beat too few or too many, the hardware does not report it: the LOAD waits forever, or later data is written to the wrong rows.
- **axis5** The order of input data is the order in which `LOAD` commands are accepted, and each row of a `LOAD` is exactly one beat.
- **axis6** When there is no `LOAD` to execute yet, the hardware accepts at most 2 beats in advance and keeps them in the input buffer for the next `LOAD`; they shall not be lost.
- **axis7** The external side shall carry out three activities independently: input, output, and command submission. It shall not wait until all input has been sent before starting to receive output, and it shall not wait until all data has been sent before submitting the `LOAD`.

Example for axis7 (DIM = 16): the commands submitted are, in order, MATMUL, STORE, a MATMUL that has to wait for this STORE, and an unrelated LOAD. If the external side waits until the LOAD data has been sent before receiving output, the STORE cannot send its data, the later MATMUL and LOAD cannot be issued, and the sequence never completes.

<!-- page -->

### 6.4 Data order

Byte order is little-endian: lower-numbered elements are in the lower bits.

- **INT8 beat:** Column j (j = 0 to DIM−1) is in `tdata`[8j+7:8j]. Input and output are the same.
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

There is only one address block on APB. The scratchpad and the accumulator are not in the APB address space and can only be accessed by commands.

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
| 15:0 | `SP_ADDR` | RW | Destination row of LOAD, or for MATMUL, the start row of A | 0x0 |
| 31:16 | `W_ADDR` | RW | For MATMUL, the start row of the weights | 0x0 |

### 8.3 CMD_ACC register

Table 8-3. CMD_ACC (offset 0x4) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 15:0 | `ACC_ADDR` | RW | Destination row of MATMUL, or start row of STORE | 0x0 |

### 8.4 CMD_PUSH register

Table 8-4. CMD_PUSH (offset 0x8) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 1:0 | `OP` | RW | Command type: 1 is LOAD, 2 is MATMUL, 3 is STORE, 0 is illegal | 0x0 |
| 2 | `WLOAD` | RW | 1: load new weights first; 0: reuse the weights in the array | 0x0 |
| 3 | `ACCUM` | RW | 1: add to the existing accumulator value; 0: overwrite | 0x0 |
| 4 | `FMT` | RW | 0: INT8 output; 1: INT32 output | 0x0 |
| 12:8 | `SHIFT` | RW | Right-shift amount for INT8 output, 0 to 31 | 0x0 |
| 31:16 | `ROWS` | RW | Number of rows | 0x0 |

- Writing this register submits one command; the other fields come from the current `CMD_SP` and `CMD_ACC` values.
- The written value is stored and can be read back whether or not the command is accepted. Reading does not submit a command.

### 8.5 STATUS register

Table 8-5. STATUS (offset 0xC) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 3:0 | `FREE` | RO | Free entries in the command queue, 0 to 12 | 0xC |

- `FREE` = 12 means that all accepted commands have completed and all output has been taken by the receiver.

### 8.6 ERROR register

Table 8-6. ERROR (offset 0x10) fields

| Bits | Name | Access | Description | Reset value |
|---|---|---|---|---|
| 0 | `BAD_OP` | RW1C | `OP` is 0 | 0x0 |
| 1 | `BAD_ROWS` | RW1C | `ROWS` is out of range | 0x0 |
| 2 | `BAD_ADDR` | RW1C | An address is out of range | 0x0 |
| 3 | `NO_WEIGHT` | RW1C | No weights have been loaded yet | 0x0 |
| 4 | `QUEUE_FULL` | RW1C | The command queue has no free entry | 0x0 |

- Section 9.4 gives the conditions that set these bits. At most one bit is 1 at any time, because new commands are not checked while `ERROR` is not 0.

## 9 Commands

### 9.1 Command operation

Table 9-1. Commands

| OP | Name | Operation |
|---|---|---|
| 1 | `LOAD` | From `s_axis`, receives ROWS rows and writes them to scratchpad rows SP_ADDR to SP_ADDR + ROWS − 1 |
| 2 | `MATMUL` | Starting at scratchpad row SP_ADDR, reads ROWS rows of A, multiplies them by the weights, and writes the result to accumulator rows ACC_ADDR to ACC_ADDR + ROWS − 1 |
| 3 | `STORE` | Starting at accumulator row ACC_ADDR, reads ROWS rows and sends them on `m_axis` |

Row order:

- For LOAD, beat i (i = 0 to ROWS−1) is written to row SP_ADDR + i.
- STORE sends rows ACC_ADDR + i (i = 0 to ROWS−1) in order. With FMT = 0, each row is one beat; with FMT = 1, each row is 4 beats, and all 4 beats are sent before the next row.

Weights of a MATMUL:

- WLOAD = 1: starting at scratchpad row W_ADDR, `DIM` rows are read first and become the new weights.
- WLOAD = 0: the weights used by the previous MATMUL are reused.
- Row W_ADDR + k holds B row k (k = 0 to DIM−1), and column j is B[k][j]. The order in which the rows enter the PE array is handled by hardware and is not visible to software.

One MATMUL processes only one weight block and at most `DIM` rows of A. Software splits larger matrices into blocks (Section 17.1).

### 9.2 Legal field ranges

Table 9-2. Field ranges

| Field | LOAD | MATMUL | STORE |
|---|---|---|---|
| `ROWS` | 1 to `SP_ROWS` | 1 to `DIM` | 1 to `ACC_ROWS` |
| `SP_ADDR` | SP_ADDR + ROWS ≤ `SP_ROWS` | SP_ADDR + ROWS ≤ `SP_ROWS` | Ignored |
| `W_ADDR` | Ignored | When WLOAD = 1, W_ADDR + DIM ≤ `SP_ROWS` | Ignored |
| `ACC_ADDR` | Ignored | ACC_ADDR + ROWS ≤ `ACC_ROWS` | ACC_ADDR + ROWS ≤ `ACC_ROWS` |
| `WLOAD` | Ignored | 0 or 1 | Ignored |
| `ACCUM` | Ignored | 0 or 1 | Ignored |
| `FMT` | Ignored | Ignored | 0 or 1 |
| `SHIFT` | Ignored | Ignored | When FMT = 0, 0 to 31; when FMT = 1, ignored |

- Address addition uses 17 bits and shall not wrap around to 0.
- Any value in an "Ignored" field has no effect on the result and does not raise an error.
- One range of rows can span banks.

### 9.3 Submission

When a write to `CMD_PUSH` completes its ACCESS phase with `pstrb_i` = 0xF, one command is checked. The outcome is either accepted or rejected; the check does not make APB wait.

### 9.4 Legality check

The conditions are checked from top to bottom in the table below, and only the first condition that holds is acted on.

Table 9-3. Command checks

| Order | Condition | Result |
|---|---|---|
| 0 | `ERROR` is not 0 | Rejected; `ERROR` is unchanged |
| 1 | `OP` = 0 | Rejected; `BAD_OP` is set to 1 |
| 2 | `ROWS` is outside the range in Table 9-2 | Rejected; `BAD_ROWS` is set to 1 |
| 3 | Any address that is not ignored is outside the range in Table 9-2 | Rejected; `BAD_ADDR` is set to 1 |
| 4 | MATMUL with WLOAD = 0, and no MATMUL with WLOAD = 1 has been accepted since reset | Rejected; `NO_WEIGHT` is set to 1 |
| 5 | `FREE` = 0 | Rejected; `QUEUE_FULL` is set to 1 |
| 6 | None of the above holds | Accepted; occupies one queue entry |

- Order 5 uses the value of `FREE` before any release in the same cycle: an entry released in that cycle does not count.
- Rejected commands have no effect at all. Commands already accepted are not affected and run to completion.
- After software writes 1 to clear `ERROR`, commands can be submitted again.
- `ERROR` does not record which command caused the error.
- No error can occur after a command is accepted. If its data never arrives, a LOAD waits forever, and only a reset can end it.
- When a `LOAD` is rejected, the 0 to 2 beats already held in the input buffer are not discarded; they are kept for the next accepted `LOAD`.

### 9.5 Command queue

Each command occupies one queue entry from acceptance to release. The queue has 12 entries, so at most 12 commands can be unreleased.

Table 9-4. FREE updates

| Event | Change in `FREE` |
|---|---|
| One command is accepted | Decreases by 1 |
| The oldest command in the queue has completed | Its entry is released; increases by 1 |
| Newer command completes first while an older command has not completed | Unchanged; waits for the older command to be released |

- Entries are released in the order of acceptance, at most one per cycle.
- When one command is accepted and another is released in the same cycle, `FREE` does not change.
- NOTE: During a very long LOAD, later MATMUL commands that have already completed still occupy queue entries. Each LOAD should be at most about 8 × DIM rows and be submitted interleaved with MATMUL commands.

![Figure 9-1. Life of a queue entry](figures/fig7_queue_en.svg)

## 10 On-chip memories

Table 10-1. Memories

| Memory | Contents of one row | Rows per bank | Banks | Ports per bank |
|---|---|---|---|---|
| scratchpad | `DIM` INT8 values | `SP_BANK_ROWS` | 4 | Single port: reads one row or writes one row per cycle |
| accumulator | `DIM` INT32 values | `ACC_BANK_ROWS` | 2 | One read port and one write port: can read one row and write one row per cycle |

- All addresses are in units of rows. The bank number is the quotient of the address divided by the rows per bank, and the address within the bank is the remainder.
- Lower-numbered columns are always in the lower bits. For column j, INT8 is bits [8j+7:8j] and INT32 is bits [32j+31:32j].
- Only full-row writes are performed; there is no byte mask.
- Scratchpad data is available 1 cycle after the read is issued.
- When the same accumulator address is read and written in the same cycle, the read returns the old value.
- The contents have no reset and no initial value.

### 10.1 Priority within one bank

Table 10-2. Arbitration between simultaneous requests to the same bank

| Bank | Requests | Rule |
|---|---|---|
| scratchpad | MATMUL read of A, MATMUL read of weights, LOAD write | The read of A has the highest priority, then the read of weights, and the LOAD write is last; only one is performed per cycle |
| accumulator | MATMUL with ACCUM = 1 (uses read and write), STORE read | MATMUL has priority; STORE waits |
| accumulator | MATMUL with ACCUM = 0 (uses write only), STORE read | Can proceed simultaneously |

- Different banks do not affect each other.
- Result: LOAD does not slow down MATMUL, and neither does STORE.
- NOTE: LOAD does not wait for a bank indefinitely. Before it completes, the queue can accept at most 11 more commands, and those MATMUL commands give up the bank when they finish reading.
- The A in use, the weights in use, the A being loaded, and the weights being loaded should each be placed in one separate bank.

## 11 Arithmetic

### 11.1 Multiply-add inside the array

For i = 0 to ROWS−1 and j = 0 to DIM−1:

`P[i][j] = wrap( Σ(k = 0 to DIM−1) A[i][k] × W[k][j], SUM_W )`

- A[i][k] is scratchpad row SP_ADDR + i, column k. W[k][j] is row k, column j of the current weight block. Both are signed INT8, and the product is 16 bits.
- The maximum absolute value of the sum is DIM × 16384, which always fits in `SUM_W`, so the wrap never actually changes the value.

### 11.2 Accumulation

`ACC[ACC_ADDR + i][j] = wrap( (ACCUM = 1 ? old value : 0) + P[i][j], 32 )`

- On INT32 overflow the value **wraps and does not saturate**.
- When accumulation starts from 0, K ≤ 131071 guarantees that INT32 does not overflow.

### 11.3 INT8 output: shift, rounding, and saturation

Here x is one INT32 element of the accumulator and n is `SHIFT` (0 to 31).

Table 11-1. Requantization steps, INT8 output

| Step | Formula |
|---|---|
| 1 Shift | q = x >>> n, an arithmetic right shift, equal to x divided by 2 to the power n, rounded toward negative infinity |
| 2 Half bit | n ≥ 1: g = x[n−1]; n = 0: g = 0 |
| 3 Lower bits | n ≥ 2 and x[n−2:0] not all 0: s = 1; otherwise s = 0 |
| 4 Round increment | c = g AND (s OR q[0]) |
| 5 Round | t = q + c, using 33 bits |
| 6 Saturate | y = min( max(t, −128), 127 ) |

- The rounding mode is round-half-even: an exact half is rounded to the even neighbor.
- The scale factor can only be a negative power of 2, that is, 2 to the power −n.
- INT32 output (FMT = 1) sends x directly, without these steps.

![Figure 11-1. INT32 to INT8 scaling datapath](figures/fig6_requant_en.svg)

### 11.4 Example 1: multiplication and scaling

A is 2 × 3 and B is 3 × 2; the remaining columns and rows are padded with 0.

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

All elements of A and B are −128, and K = DIM.

Table 11-5. Example 3, bit width and overflow

| Item | DIM = 16 | DIM = 64 |
|---|---|---|
| One element, DIM × 16384 | 262144 | 1048576 |
| Bits required, signed | 20 | 22 |
| Wrong result with 1 bit fewer | −262144 | −1048576 |
| Number of accumulations that reach exactly 2147483648 | 8192 | 2048 |
| Result after that accumulation, wrapped | −2147483648 | −2147483648 |

## 12 Command ordering

### 12.1 Issue

- **ord1** Commands are issued in the order of acceptance, at most one per cycle. When the oldest unissued command cannot be issued, all later commands wait.
- **ord2** LOAD, MATMUL, and STORE each have one execution unit, and the three units can run at the same time.
- **ord3** Each unit executes commands in the order of issue. The LOAD unit and the STORE unit each hold at most 2 uncompleted commands: 1 executing and 1 waiting.
- **ord4** The MATMUL unit holds at most 3 commands whose A has not been fully fed in: 1 executing and 2 waiting. This allows the weight block of the command after next to start loading in the same cycle as the switch to the next command.
- **ord5** Before issue, the row ranges are compared with those of every older, uncompleted command. If an entry in Table 12-1 matches, the new command waits for that command to complete.

### 12.2 Dependencies

Table 12-1. Dependencies: which older commands a new command waits for

| New command | Older LOAD | Older MATMUL | Older STORE |
|---|---|---|---|
| LOAD | No wait | The scratchpad range written overlaps its A or weights | No wait |
| MATMUL | A or the weights overlap the range it writes | The accumulator ranges overlap and the two ACC_ADDR values differ | The accumulator ranges overlap |
| STORE | No wait | The accumulator ranges overlap | No wait |

- LOAD and LOAD, or STORE and STORE, are executed in order by the same unit, so no wait is needed.
- MATMUL with WLOAD = 0 has no weight range. With WLOAD = 1, the weight range is `DIM` rows.
- Each range is [start row, start row + number of rows − 1]. Ranges overlap only if they share at least one row; adjacent ranges do not overlap.

### 12.3 Completion

- **LOAD:** The last row has been written to the scratchpad.
- **MATMUL:** The last row has been written to the accumulator and can be read in the next cycle.
- **STORE:** The last beat has been accepted by the receiver.

### 12.4 Same ACC_ADDR in consecutive MATMUL commands

When two MATMUL commands have the same `ACC_ADDR`, no wait is needed. Two successive reads of the same row are at least `MIN_GAP` = 4 cycles apart, so the accumulator read, add, and write shall satisfy the following:

- **acc1** For a read issued in cycle t, the write occurs no later than cycle t + 3, and a read in cycle t + 4 shall see the new value.

NOTE: If the write is 1 cycle late, the next command reads the old value and one accumulation is lost without any error message. When the `ACC_ADDR` values differ but the ranges overlap, the interval can be as short as 1 cycle, so a wait is needed.

## 13 State machine

The MATMUL unit has one state machine, named `exec_state`, whose reset state is `IDLE`. The other units have only counters and per-command flags, and no state machine.

The cycle to which a state belongs is based on the time the scratchpad read is issued.

Table 13-1. States

| State | Operation | Initial state |
|---|---|---|
| `IDLE` | No command to compute | Yes |
| `WEIGHT_WAIT` | Reads weights only, one row per cycle; A cannot start yet | No |
| `COMPUTE` | During the first ROWS cycles, reads one row of A per cycle; at the same time reads the weights of the next command (when WLOAD = 1) | No |

Signals used in the conditions:

- `nxt`: the next command to compute has been issued to this unit.
- `w_ok`: that command has WLOAD = 0, or reads have been issued for all of its `DIM` weight rows. The cycle in which the last row is issued also counts; the condition shall not wait until the data is received.
- `last`: this is the max(ROWS, 4)-th cycle of the current command.

Table 13-2. State transitions, evaluated once per cycle

| Current state | Condition | Next state | Description |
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

- On entering `COMPUTE` to start a new command, if its WLOAD = 1, the two weight registers in the PEs are swapped.
- Reading the weights of the next command can start as early as the cycle in which the current command enters `COMPUTE`.
- When reading A and reading weights use the same bank, reading A has priority and the weights wait.

![Figure 13-1. exec_state diagram; the numbers follow Table 13-2 from top to bottom](figures/fig3_exec_fsm_en.svg)

## 14 Timing requirements

This chapter applies to DIM = 16 and DIM = 64. All of tr1 to tr8 shall be met, and each of them needs a test.

### 14.1 How cycles are counted

The rising edges of `clk_i` are numbered in sequence. Each event occurs on one particular rising edge, and the number of cycles between two events is the difference between the two numbers.

Table 14-1. Events: the rising edge on which each event occurs

| Event | Rising edge |
|---|---|
| Accept | The write to `CMD_PUSH` completes its ACCESS phase and the command is accepted |
| Start | For a MATMUL, the scratchpad accepts the read command for the first row of A |
| Done (completion) | LOAD: the last row is written to the scratchpad. MATMUL: the last row is written to the accumulator. STORE: the last beat is transferred |
| Release | `FREE` increases by 1 because of this command |

**Issuable time E** is the earliest time at which a command can be issued to its execution unit. E is the latest of the following times, all of which are calculated from the events in the table above, regardless of the cycle in which the hardware actually issues the command:

1. This command is accepted.
2. E + 1 of the previous command.
3. The completion of every command that Table 12-1 says to wait for.
4. The execution unit has room. For LOAD and STORE, this is the completion of the 2nd previous command of the same type; for MATMUL, it is the start time of the 3rd previous MATMUL + max(its ROWS, 4).

Symbols:

- n is the current MATMUL and m is the previous MATMUL. start(n) is the start time of n, E(n) is the issuable time of n, and ROWS(m) is the number of rows of m.
- k is the number of rows for which the two compete for the same scratchpad bank: in m, the rows of A whose bank also holds weights of n are counted, and k is that count. When the banks are completely different, k = 0; when everything is in the same bank, k = ROWS(m).
- When there is no previous MATMUL, in tr2a and tr2b only the max( ) term with E(n) remains, and k = 0.

<!-- page -->

### 14.2 Timing limits

**tr1** LOAD latency: from the starting point to done ≤ ROWS + 8 cycles;\
DIM = 16, ROWS = 16: ≤ 24 cycles;\
DIM = 64, ROWS = 64: ≤ 72 cycles.

- The starting point is the latest of three times: E, the completion of the previous LOAD, and the time at which the first beat of this LOAD has `s_axis_tvalid_i` = 1.
- Precondition: the input data is not interrupted, and there is no competition with a MATMUL for the same scratchpad bank.

**tr2a** MATMUL start, n with WLOAD = 1: start(n) ≤ max( start(m) + DIM, E(n) + DIM + 6 ) + k;\
DIM = 16: start(n) ≤ max( start(m) + 16, E(n) + 22 ) + k;\
DIM = 64: start(n) ≤ max( start(m) + 64, E(n) + 70 ) + k.

**tr2b** MATMUL start, n with WLOAD = 0: start(n) ≤ max( start(m) + max(ROWS(m), 4), E(n) + 6 );\
DIM = 16, ROWS(m) = 16: start(n) ≤ max( start(m) + 16, E(n) + 6 );\
DIM = 64, ROWS(m) = 64: start(n) ≤ max( start(m) + 64, E(n) + 6 ).

**tr3** MATMUL latency: from start to done ≤ 2 × DIM − 2 + ROWS + 14 cycles;\
DIM = 16, ROWS = 16: ≤ 60 cycles; ROWS = 1: ≤ 45 cycles;\
DIM = 64, ROWS = 64: ≤ 204 cycles; ROWS = 1: ≤ 141 cycles.

**tr4** STORE latency: from the starting point to done ≤ number of beats + 12 cycles;\
DIM = 16, ROWS = 16: INT8 ≤ 28 cycles, INT32 ≤ 76 cycles;\
DIM = 64, ROWS = 64: INT8 ≤ 76 cycles, INT32 ≤ 268 cycles.

- Number of beats: INT8 is ROWS, INT32 is 4 × ROWS.
- The starting point is the later of two times: E, and the completion of the previous STORE.
- Precondition: `m_axis_tready_i` is always 1, and there is no competition with a MATMUL with ACCUM = 1 for the same accumulator bank.

**tr5** MATMUL read rate: for ROWS consecutive cycles after the start, one row of A is read in every cycle, and the reads shall not pause;\
DIM = 16, ROWS = 16: 16 consecutive cycles;\
DIM = 64, ROWS = 64: 64 consecutive cycles.

**tr6** Concurrency: when LOAD, MATMUL, and STORE execute at the same time using different banks, the limits of tr1 to tr5 increase by 0 cycles;\
DIM = 16: increase by 0 cycles;\
DIM = 64: increase by 0 cycles.

**tr7** Release latency: release time of command i ≤ max( done(i) + 2, release(i−1) + 1 ), where i−1 is the previously accepted command;\
DIM = 16: ≤ 2 cycles after done if the previous command has already been released;\
DIM = 64: ≤ 2 cycles after done if the previous command has already been released.

**tr8** Register update: the effect of a write to `CMD_PUSH` or `ERROR` shall be visible to the 1st APB transfer after it;\
DIM = 16: the 1st transfer; a back-to-back transfer completes 2 cycles later;\
DIM = 64: the 1st transfer; a back-to-back transfer completes 2 cycles later.

<!-- page -->

### 14.3 Additional notes

- **tr1 at the maximum ROWS:** DIM = 16, ROWS = 2048: ≤ 2056 cycles; DIM = 64, ROWS = 8192: ≤ 8200 cycles.
- **Bank conflicts in tr2a:** When two successive MATMUL commands both arrive in time, the interval with k = 0 is DIM; when A and the weights are entirely in the same bank and ROWS(m) = DIM, the interval is 2 × DIM (DIM = 16: 32; DIM = 64: 128).
- **Interval in tr2b:** DIM = 16: 4 to 16 cycles; DIM = 64: 4 to 64 cycles; determined by ROWS(m).
- **When a command does not arrive in time:** If the queue is full, APB is slow to submit, or the command waits for another command, E(n) becomes later and the limit grows with it. tr2a and tr2b therefore need no precondition such as "the queue is not full".
- **Details of tr8:** After a write to `CMD_PUSH`, the next read needs to return the new `FREE` and `ERROR`, and the next write to `CMD_PUSH` also needs to be checked against the new values. After 1 is written to clear `ERROR`, a command submitted immediately afterwards can be accepted.
- Submitting one command takes 1 to 3 register writes of 2 cycles each, so at most 6 cycles.

**Total time of a batch of MATMUL commands (the sum of tr2a, tr2b, and tr3, not an additional requirement):** When the first has WLOAD = 1, every one arrives in time, and k = 0, the time from E of the first to the completion of the last ≤ DIM + sum of the intervals + (2 × DIM − 2 + ROWS of the last) + 20 cycles.

Table 14-2. Total time for one MATMUL only, WLOAD = 1

| DIM | ROWS | Calculation | Limit (cycles) |
|---|---|---|---|
| 16 | 16 | 16 + (30 + 16) + 20 | 82 |
| 16 | 1 | 16 + (30 + 1) + 20 | 67 |
| 64 | 64 | 64 + (126 + 64) + 20 | 274 |
| 64 | 1 | 64 + (126 + 1) + 20 | 211 |

### 14.4 Example of calculating the limits

DIM = 16. All three MATMUL commands have ROWS = 16 and WLOAD = 1, A and the weights are in different banks (k = 0), and there are no dependencies between the commands. Every command is assumed to complete exactly at its limit. As a result, the 2nd command arrives in time and the interval is 16; the 3rd is submitted too late, so E determines its limit.

Table 14-3. Example, calculation of the limits

| Command | Accepted | E | Start limit | Done limit |
|---|---|---|---|---|
| 1st | 100 | 100 | 100 + 22 = 122 | 122 + 60 = 182 |
| 2nd | 106 | 106 | max( 122 + 16, 106 + 22 ) = 138 | 138 + 60 = 198 |
| 3rd | 160 | 160 | max( 138 + 16, 160 + 22 ) = 182 | 182 + 60 = 242 |

![Figure 14-1. Two overlapping MATMUL commands, DIM = 16](figures/fig4_matmul_timing_en.svg)

## 15 Back-pressure

### 15.1 Behavior

Table 15-1. Stall behavior

| Situation | Required behavior |
|---|---|
| Input data does not arrive | Only the LOAD waits. Commands that have been issued and are unrelated to it continue to execute |
| LOAD cannot get the bank, or there is no LOAD to execute | After the input buffer fills its 2 entries, `s_axis_tready_o` = 0 |
| `m_axis_tready_i` = 0 | STORE stops reading the accumulator, and data already read is retained. MATMUL commands that have been issued continue to execute |
| The command queue is full | New commands are rejected and `QUEUE_FULL` is set to 1; APB does not wait |

NOTE: While the output is stalled, the STORE unit holds at most 2 commands. The 3rd STORE cannot be issued, and all commands after it also wait. When there are only 2 STORE commands ahead, later unrelated MATMUL commands can execute as usual.

### 15.2 Output buffer requirements

- **obuf1** While `m_axis_tready_i` = 0, there shall be storage for every row that has been read from the accumulator but not yet sent, and the row shall not be lost or duplicated.
- **obuf2** When `m_axis_tready_i` is always 1 and there is no bank conflict, the output shall send one beat in every cycle and meet tr4.
- NOTE: The number of buffer entries is up to the design. With about 5 cycles from the accumulator read to the output, only 2 entries make the output intermittent, which does not meet tr4; 5 or more entries are enough.
- NOTE: While the output is stalled, a MATMUL can still read the same accumulator bank, so the SRAM output cannot be relied on to hold the data.

## 16 Verification requirements

### 16.1 What to compare and when

Expected values come from a reference model that is independent of the RTL. The reference model executes the commands one at a time in the order submitted and has no concept of cycles. Its arithmetic results also need to be compared with an independently written 64-bit integer matrix multiplication program; the two share no code.

Table 16-1. Comparison points

| Compared item | When |
|---|---|
| `m_axis_tdata_o` | Compared byte by byte at each beat transfer |
| `CMD_SP`, `CMD_ACC`, and `CMD_PUSH`, all 9 fields | At each read-back |
| `ERROR`, all 5 fields | Read back after each command submission and after each clear |
| `STATUS` field `FREE` | When all commands have completed; or when the oldest command is waiting for input data or for `m_axis_tready_i` and all other commands have stopped |
| `prdata_o`, `pslverr_o` | Every APB transfer |
| Reset during execution | Only beats transferred before the reset are compared; both sides then restart, and every row that is used is loaded again |

- The 5 registers have 15 fields in total, all of which need to be compared.
- Cycle counts are not compared with the reference model; they are checked separately using the formulas in Chapter 14.
- Random tests use at least 32 seeds. `FREE` is read before each command is submitted, and the command is submitted only if it is greater than 0. `QUEUE_FULL` is compared only in directed cases.

The reference model also needs to match, byte by byte, the results in `arch-explore/` that have already been compared with the Gemmini RTL. That match covers only these cases and does not mean full equivalence with Gemmini.

Known difference: when the absolute value of an accumulator element exceeds 16777216 (2 to the power 24), the INT8 result can differ from Gemmini, because Gemmini converts it to float32 before scaling. For example, with SHIFT = 18 and x = 29229055, this specification gives 111 and Gemmini gives 112. In this case Section 11.3 takes precedence.

Table 16-2. Reference cases compared with Gemmini RTL results

| DIM | Output | M×K×N and SHIFT |
|---|---|---|
| 16 | INT32 | 16×16×16, 32×32×32, 64×64×64, 64×256×64, 8×8×32 |
| 16 | INT8 | 8×1024×128 (SHIFT = 12), 32×640×128 (SHIFT = 11) |
| 16 | INT8, two attention steps | 4×64×256, 4×256×64 (SHIFT is 10 for both) |
| 64 | INT32 | 64×64×64, 1×256×256, 128×1024×64 |
| 64 | INT8 | 32×4096×448 (SHIFT = 13), 128×2560×512 (SHIFT = 12) |

### 16.2 Required cases

Table 16-3. Shapes and values

| Category | Cases |
|---|---|
| Shapes | ROWS = 1, 3, 4, DIM−1, DIM; K and N smaller than one block; M, K, and N equal to 1 |
| Addresses | Exactly up to the last row; 1 row beyond the end; ranges of A, weights, LOAD, and STORE that span banks |
| Multiply-add | All elements of A and B are −128 |
| INT32 overflow | Both the positive and the negative direction |
| Scaling | SHIFT = 0, 1, 31; exact half with odd and even quotients, positive and negative; t = 127, 128, −128, −129 |

Table 16-4. Commands and protocol

| Category | Cases |
|---|---|
| Commands | Overwrite then accumulate; accumulate then overwrite; 2 or more consecutive commands with WLOAD = 0; consecutive accumulation with ROWS = 1 and the same ACC_ADDR; partially overlapping ACC_ADDR ranges |
| Dependencies | Every entry in Table 12-1 that requires a wait: one case overlapping by exactly 1 row and one case exactly adjacent without overlap |
| Queue | 0, 1, 11, and 12 entries. Submit 12 LOAD commands without supplying data; the 13th command shall be rejected |
| Errors | Every kind of ERROR; when two hold at the same time, only the first is recorded; all commands submitted before the clear are rejected; operation can continue after the clear |
| Rejected LOAD | With 2 beats held in the input buffer, LOAD is rejected; after correction the remaining data is sent and the result is correct |
| Stalls | Random stalls on input and output independently; long output stalls with 2 and with 3 STORE commands ahead |
| Reset | Reset in the middle of each of the three kinds of command; repeating them afterwards gives correct results |
| APB | Nonexistent address; unaligned address; `pstrb_i` not 0xF, one case with an existing address and one with a nonexistent address; read-back immediately after a write |
| Parameters | Function needs to be verified for DIM = 4, 16, 64; 3, 5, 10, 15, 40, 65 shall fail at elaboration |

### 16.3 Bug injection

Bug injection confirms that the checkers can detect errors. Each item shall make at least one test FAIL, and the control group without injected bugs shall PASS.

Table 16-5. Injected functional errors

| Injected bug | Cases that detect it |
|---|---|
| Exact half rounded toward positive infinity | Scaling, exact half |
| Exact half rounded away from 0 | Scaling, exact half |
| Fraction simply truncated | Scaling |
| Lower saturation limit written as −127 | Scaling, t ≤ −128 |
| `SUM_W` 1 bit too narrow | All elements of A and B are −128 |
| Accumulator changed to saturate | INT32 overflow |
| Weight row order reversed | INT32 output |
| Wrong order of the four INT32 beats | INT32 output |
| Weight registers still swapped when WLOAD = 0 | 2 or more consecutive commands with WLOAD = 0 |
| `ACCUM` ignored | Overwrite then accumulate, accumulate then overwrite |

Table 16-6. Injected control and timing errors

| Injected bug | Cases that detect it |
|---|---|
| Dependency not checked, once for each entry in Table 12-1 | Dependency cases combined with stalls |
| `MIN_GAP` changed to 1; accumulator written 1 cycle late | ROWS = 1 to 4, consecutive accumulation with the same ACC_ADDR |
| One beat lost or duplicated during a stall; `tdata` changes while waiting | Stall cases, stream protocol checks |
| Queue entry released at issue; queue with 11 or 13 entries | 12 LOAD commands without data |
| Wrong priority order in `ERROR`; commands still accepted after an error | Error cases |
| After a write to `CMD_PUSH`, `FREE` or `ERROR` updated 1 transfer late | Read-back immediately after a write (tr8) |
| Weight loading not overlapped; MATMUL unit accepts only 1 extra command; weight loading counted as complete only when the data is received | tr2a |
| 12 more cycles from the array to the accumulator | tr3 |
| Output buffer with only 2 entries | tr4 |
| LOAD given priority over reading A | tr5 |
| Three kinds of command unable to execute at the same time | tr6 |

### 16.4 Timing measurement

- For tr1 to tr5 and tr7, a testbench monitor records the events in Table 14-1, follows Section 14.1 to calculate E and the limits, and needs to check every command.
- For tr6, a case that executes the three kinds of command at the same time in different banks is used, and tr1 to tr5 are checked again. For tr8, back-to-back APB transfers are used.
- To measure intervals with ROWS smaller than 6, one LOAD is submitted without data, 11 MATMUL commands that depend on it are queued behind it, and the data is then supplied. Every MATMUL then arrives in time for the previous one.
- For DIM = 64, a run of 40 MATMUL commands with WLOAD = 0 needs to be tested, once with ROWS = 4 and once with 13.
- The timing of a whole batch can also be confirmed without internal signals: place a STORE after the last MATMUL; for the first MATMUL, the time from its E to the last beat shall not exceed the total time in Section 14.3 plus tr4.

## 17 Programming guide

This chapter is for software and testbench developers and adds no new hardware requirements.

### 17.1 Splitting into blocks

- Split K into blocks of `DIM`; each weight block is the part of B with `DIM` rows × `DIM` columns. For the same output block, the first K block uses ACCUM = 0 and the rest use ACCUM = 1.
- When K is less than `DIM`, pad the extra columns of A and the extra weight rows with 0. When N is less than `DIM`, pad the extra weight columns with 0.
- When M is greater than `DIM`, submit several MATMUL commands in succession with the same weight block: the first with WLOAD = 1 and the rest with WLOAD = 0.

### 17.2 Error handling

- **Checking each command:** Read `ERROR` once after each command, at a cost of 2 cycles. On an error, clear `ERROR`, correct the command, and submit it again.
- **Checking a whole batch:** Read `ERROR` only after the whole batch has been submitted. On an error, it is not known which command was the first not to be accepted, so the only option is to reset and start over.
- After a rejected LOAD is corrected, the data needs to continue from the beat that has not yet been accepted; it shall not be sent again from the beginning. The only way to discard data already accepted is a reset.

### 17.3 Complete example

DIM = 16, computing the example in Section 11.4. The weights start at row 512 (bank 1), A starts at row 0 (bank 0), and the result starts at accumulator row 0.

Table 17-1. Register writes

| Order | Command | CMD_SP | CMD_ACC | CMD_PUSH |
|---|---|---|---|---|
| 1 | LOAD, 16 weight rows | 0x200 | 0x0 | 0x100001 |
| 2 | LOAD, A, 2 rows | 0x0 | 0x0 | 0x20001 |
| 3 | MATMUL, WLOAD = 1, ACCUM = 0 | 0x2000000 | 0x0 | 0x20006 |
| 4 | STORE, INT8, SHIFT = 3 | 0x2000000 | 0x0 | 0x20303 |
| 5 | MATMUL, WLOAD = 0, ACCUM = 1 | 0x2000000 | 0x0 | 0x2000A |
| 6 | STORE, INT32 | 0x2000000 | 0x0 | 0x20013 |

- Registers whose value does not change need not be written again. Commands 4 and 6 ignore `CMD_SP`.
- The input is 18 beats in total: one beat for each of B rows 0 to 2, 13 beats of 0, and then A, 2 rows. B row 0, [10, −3], is `tdata`[15:0] = 0xFD0A, and the remaining bits are 0.

Table 17-2. Expected output; all bits not listed are 0

| Beat | Command and contents | Values | Lower bits of `tdata` |
|---|---|---|---|
| 1 | Command 4, row 0 | −2, −1 | [15:0] = 0xFFFE |
| 2 | Command 4, row 1 | 91, −128 | [15:0] = 0x805B |
| 3 | Command 6, row 0, beat 0 | −32, −22 | [63:0] = 0xFFFFFFEAFFFFFFE0 |
| 4 to 6 | Command 6, row 0, beats 1 to 3 | 0 | All 0 |
| 7 | Command 6, row 1, beat 0 | 1456, −2534 | [63:0] = 0xFFFFF61A000005B0 |
| 8 to 10 | Command 6, row 1, beats 1 to 3 | 0 | All 0 |

## Appendix A Sources of numbers

Paths are relative to the root directory of this repo. **Design choice** means a value decided by this specification with no measurement behind it. **Formula** means that the value can be recalculated from this document.

Table A-1. Decisions and measured values

| Number | Type | Source or reason |
|---|---|---|
| DIM = 16, 64 | Project decision | `project-plan.md` D18, D25 |
| Weights held in the array | Project decision | `npu-core/project-plan.md` Section 2; `arch-explore/arch-params/arch_spec.csv`, where `dataflow` is WS |
| Single-port scratchpad | Project decision | `project-plan.md` D24 |
| Command queue of 12 entries, occupied from acceptance to in-order release | Project decision | `project-plan.md` D19, D26 |
| Scale factor limited to negative powers of 2, SHIFT 0 to 31, round-half-even | Project decision | `project-plan.md` D26 |
| DIM = 64 capacities of 512 and 256 KiB | Model result | `arch-explore/arch-params/arch_spec.csv`, `spad_kib_per_array` and `acc_kib_per_array` |
| DIM = 16 capacities of 32 and 16 KiB | Scaled down proportionally | `arch-explore/rtl-multi/ArchExploreMultiConfigs.scala`, `sp_capacity` and `acc_capacity` |
| 4 and 2 banks | Same as Gemmini | `project-plan.md` Section 3.6, on the RTL configuration |
| MATMUL limited to at most `DIM` rows | Same as Gemmini | `arch_spec.csv`, `max_rows_per_command` |
| `SUM_W`, DIM = 64 is 22 bits | Formula | `arch_spec.csv`, `pe_accumulator_bits` |
| Intervals of DIM and max(ROWS, 4) | Gemmini RTL | `project-plan.md` Section 3.5, on which times in the model change |
| Array traversal, 2 × DIM − 2 + ROWS | Formula, consistent with RTL | `arch-explore/rtl-scale/README.md`, MatMul measurement notes; `matmul_first_load.csv` |
| 1000 MHz | Assumed value, never synthesized | `arch_spec.csv`, `clock_ghz` |

Table A-2. Design choices

| Number or rule | Reason |
|---|---|
| DIM can also be 4 | Only 16 PEs, so verification and flow checks are faster |
| INT32 accumulation wraps | No saturation logic needed; it does not occur when K ≤ 131071 |
| Accumulator with one read port and one write port | Accumulation needs to read one row and write one row in every cycle |
| tr2a and tr2b: 6; tr3: 14 | Fixed delays of command issue, the PE array pipeline, and accumulator read, add, and write; they do not grow with DIM |
| tr1: 8; tr4: 12; tr7: 2 | Fixed delays of issue, SRAM read, scaling, and output, including margin |
| `DIM` bytes per beat | The scratchpad can write only one row per cycle |
| Address and ROWS fields of 16 bits | Enough for DIM = 64, which has 8192 rows |
| Address block of 4096 bytes, `paddr_i` of 12 bits | Common APB block size |
| Nonexistent addresses read as 0 without an error | Simple logic; the cost is that the bus reports no error when software writes to a wrong address |
| rst1 and rst2: 4 cycles | The internal synchronizer has 2 stages; this doubles it for margin |
| Input buffer of 2 entries | When valid and ready are both registered outputs, accepting one beat in every cycle takes at least 2 entries |
| 1 or 2 extra commands held in each unit | The next command can start immediately when the previous one ends |
| Reads have priority over LOAD writes | After the array starts computing it does not stop, which is what makes tr5 hold |
| In-order issue, in-order release | Simple control; when the oldest command is stalled, `FREE` is determined only by the submission order and can be compared with the reference model |
| No record of which command caused an error | No added hardware; see Section 17.2 for the software procedure |
| Each LOAD should be at most about 8 × DIM rows | When a LOAD is too long, later MATMUL commands that have already completed keep occupying the queue. This is only a recommended value |
| Output about 5 cycles, buffer of 5 or more entries | The 5 cycles from the accumulator read to the output is an estimate. When the output is stalled, all rows read during this time have to fit |
| At least 32 seeds for random tests | Amount of verification; no measurement behind it |
| Test of 40 MATMUL commands, ROWS = 4 and 13 | 40 is far more than the 12 queue entries. For DIM = 64, ROWS = 4 makes the array wait for the queue, and 13 is approximately the smallest number of rows that needs no wait (estimate) |
