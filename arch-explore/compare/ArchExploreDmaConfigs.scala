package chipyard

import org.chipsalliance.cde.config.Config

// 對照用的 RTL：與 ArchExploreGemminiConfigs.scala 的兩個 SoC 相同，只改 max_in_flight_mem_reqs。
// 這個參數決定兩件事：同時在途的 DMA request 數，以及能同時追蹤的 mvin／mvout 指令數
//   nCmds = max_in_flight_mem_reqs / DIM + 1（LoadController.scala:84、StoreController.scala:146）
// 32x32 取 31 與 32：在途 request 幾乎相同，nCmds 是 1 與 2，差異只能來自 nCmds。
// 16x16 取 15：與原本的 16 相比，nCmds 從 2 變成 1。
object ArchExploreDma {
  def cfg(dim: Int, inflight: Int) =
    (if (dim == 16) ArchExploreGemmini.dim16 else ArchExploreGemmini.dim32)
      .copy(max_in_flight_mem_reqs = inflight, headerFileName = s"gemmini_params_dim${dim}_dma$inflight.h")
}
class ArchExploreDmaBase(dim: Int, inflight: Int) extends Config(
  new gemmini.DefaultGemminiConfig(ArchExploreDma.cfg(dim, inflight)) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.WithSystemBusWidth(128) ++
  new chipyard.config.AbstractConfig)

class ArchExploreGemmini16Dma15Config extends ArchExploreDmaBase(16, 15)
class ArchExploreGemmini32Dma31Config extends ArchExploreDmaBase(32, 31)
class ArchExploreGemmini32Dma32Config extends ArchExploreDmaBase(32, 32)
