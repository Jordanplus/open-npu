package chipyard

import org.chipsalliance.cde.config.Config
import gemmini.{CapacityInKilobytes, Dataflow, GemminiConfigs}

// 架構探索用的兩個 SoC：Rocket + Gemmini 16x16、Rocket + Gemmini 32x32。
// 唯一差別是 meshRows/meshColumns（以及只影響產生檔名的 headerFileName）。
// 下面列出的其他參數等於 Gemmini 預設值，明寫出來是為了讓比較條件一眼可見。
object ArchExploreGemmini {
  private def square(dim: Int) = GemminiConfigs.defaultConfig.copy(
    tileRows = 1, tileColumns = 1,
    meshRows = dim, meshColumns = dim,
    dataflow = Dataflow.BOTH,                 // 同一份 RTL 可用指令切換 WS / OS
    sp_capacity = CapacityInKilobytes(256),
    acc_capacity = CapacityInKilobytes(64),
    sp_banks = 4,
    acc_banks = 2,
    dma_maxbytes = 64,
    dma_buswidth = 128,
    headerFileName = s"gemmini_params_dim$dim.h"  // 每個 config 一份標頭檔，不會互相覆蓋
  )
  val dim16 = square(16)
  val dim32 = square(32)
}

class ArchExploreGemmini16Config extends Config(
  new gemmini.DefaultGemminiConfig(ArchExploreGemmini.dim16) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.WithSystemBusWidth(128) ++
  new chipyard.config.AbstractConfig)

class ArchExploreGemmini32Config extends Config(
  new gemmini.DefaultGemminiConfig(ArchExploreGemmini.dim32) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.WithSystemBusWidth(128) ++
  new chipyard.config.AbstractConfig)
