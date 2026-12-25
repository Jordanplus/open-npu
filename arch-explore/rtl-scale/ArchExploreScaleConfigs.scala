package chipyard

import org.chipsalliance.cde.config.Config
import gemmini.CapacityInKilobytes

// P5a 用的四個 SoC：Rocket + Gemmini 16x16、32x32、64x64、128x128，全部用同一組容量。
// 以 ArchExploreGemminiConfigs.scala（P3）的參數為底，只改陣列大小、scratchpad 與 accumulator 容量、標頭檔名。
// 容量加大的原因：Gemmini 要求每個 accumulator bank 的列數是陣列邊長的倍數，64 KiB 放不下 128x128；
// 四種陣列用同一組容量，比較時才只剩陣列大小這一個變因。
// DMA 維持 dma_maxbytes = 64：128x128 的一列 int8 是 128 bytes，由 Gemmini 的 DMA 自己拆成兩筆，不必改參數。
object ArchExploreScale {
  def cfg(dim: Int) = ArchExploreGemmini.dim16.copy(
    meshRows = dim, meshColumns = dim,
    sp_capacity = CapacityInKilobytes(1024),
    acc_capacity = CapacityInKilobytes(512),
    headerFileName = s"gemmini_params_scale_dim$dim.h")
}
class ArchExploreScaleBase(dim: Int) extends Config(
  new gemmini.DefaultGemminiConfig(ArchExploreScale.cfg(dim)) ++
  new freechips.rocketchip.rocket.WithNHugeCores(1) ++
  new chipyard.config.WithSystemBusWidth(128) ++
  new chipyard.config.AbstractConfig)

class ArchExploreScale16Config extends ArchExploreScaleBase(16)
class ArchExploreScale32Config extends ArchExploreScaleBase(32)
class ArchExploreScale64Config extends ArchExploreScaleBase(64)
class ArchExploreScale128Config extends ArchExploreScaleBase(128)
