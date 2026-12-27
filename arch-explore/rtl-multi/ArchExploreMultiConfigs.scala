package chipyard

import org.chipsalliance.cde.config.Config
import freechips.rocketchip.subsystem.{WithEdgeDataBits, WithExtMemSbusBypass, WithInclusiveCache, WithNBanks, WithNMemoryChannels}
import gemmini.CapacityInKilobytes

// P5b 的五個 SoC，每個參數的理由見 project-plan.md §3.6「RTL 設定」。以 P3 的 dim16 為底，下面只寫不同的。
// 短名（log、CSV 用）：quad16_dp、quad16_sp、one64_dp、quad64_dp、quad64_sp；dp／sp 是 scratchpad 讀寫各一個 port／共用一個 port。
// 另有兩個 Q = 12 的（D19），短名加 _q12，其餘參數和同名的相同。Q 是 tag queue 筆數，也就是陣列最多同時記幾個還沒算完的指令，上游是 6。
// 第二版（D21，§3.7）的五個短名多了 _n256（quad16_dp_n256、one64_dp_n256、quad64_dp_n256、quad64_sp_n256、quad64_dp_n256_q12）：N = 256，其餘參數和第一版同名的相同。N 是一個 Gemmini 最多同時幾筆在途的讀取（寫入也是），第一版是 128。
object ArchExploreMulti {
  // 16x16 的容量取 64x64 的 1/16（32／16 KiB），以「陣列邊長 D 列為一塊」算，兩者都是 scratchpad 128 塊、每個 bank 32 塊、
  // accumulator 16 塊，所以切塊的容量與 bank 規則、LoopMatmul 的指令順序都相同，16x16 才能拿來預先驗證 64x64 的程式。
  def cfg(dim: Int, dualPort: Boolean, name: String, q: Int, n: Int) = ArchExploreGemmini.dim16.copy(
    meshRows = dim, meshColumns = dim,
    sp_capacity = CapacityInKilobytes(dim * dim / 8),
    acc_capacity = CapacityInKilobytes(dim * dim / 16),
    sp_singleported = !dualPort,
    dma_buswidth = 512,
    max_in_flight_mem_reqs = n,
    n_simultaneous_matmuls = if (q == 6) -1 else q - 1,   // patches/tag-queue-entries.patch 加的欄位；-1 是上游原本的算法，得到 6 筆
    headerFileName = s"gemmini_params_multi_$name.h")   // 每個設定一份標頭檔，不會互相覆蓋
}

// 8 個 L2 bank 時 serial TileLink 的 sink ID 需要 9 bits，上游的 8 bits 會產生失敗。和量測無關。
class ArchExploreMultiSerialSinkBits(n: Int) extends Config((site, here, up) => {
  case testchipip.serdes.SerialTLKey => up(testchipip.serdes.SerialTLKey).map(p => p.copy(bundleParams = p.bundleParams.copy(sinkBits = n)))
})

// CPU 與 Gemmini 以外的部分，每個 SoC 完全相同
class ArchExploreMultiUncore extends Config(
  new WithExtMemSbusBypass ++                       // 記憶體多一組位址（+0x10_0000_0000），由系統匯流排直接到通道，不經過 L2
  new ArchExploreMultiSerialSinkBits(10) ++
  new chipyard.config.WithExtMemIdBits(6) ++
  new WithEdgeDataBits(256) ++                      // 不用 512：上游 SimDRAM.v 的寫入遮罩只有 32 bits
  new WithNMemoryChannels(16) ++
  new WithInclusiveCache(capacityKB = 512) ++
  new WithNBanks(8) ++
  new chipyard.config.WithSystemBusWidth(512) ++
  new chipyard.config.WithPeripheryBusFrequency(1000.0) ++   // 六個匯流排同頻，沒有跨時脈的等待
  new chipyard.config.WithMemoryBusFrequency(1000.0) ++
  new chipyard.config.WithControlBusFrequency(1000.0) ++
  new chipyard.config.WithSystemBusFrequency(1000.0) ++
  new chipyard.config.WithFrontBusFrequency(1000.0) ++
  new chipyard.config.WithOffchipBusFrequency(1000.0))

class ArchExploreMultiBase(tiles: Int, dim: Int, dualPort: Boolean, name: String, q: Int = 6, n: Int = 128) extends Config(
  new gemmini.DefaultGemminiConfig(ArchExploreMulti.cfg(dim, dualPort, name, q, n)) ++
  new freechips.rocketchip.rocket.WithNHugeCores(tiles) ++   // 每個 tile 是 1 個 Rocket 加自己的 Gemmini
  new ArchExploreMultiUncore ++
  new chipyard.config.AbstractConfig)

class ArchExploreMultiQuad16DpConfig extends ArchExploreMultiBase(4, 16, true, "quad16_dp")
class ArchExploreMultiQuad16SpConfig extends ArchExploreMultiBase(4, 16, false, "quad16_sp")
class ArchExploreMultiOne64DpConfig extends ArchExploreMultiBase(1, 64, true, "one64_dp")
class ArchExploreMultiQuad64DpConfig extends ArchExploreMultiBase(4, 64, true, "quad64_dp")
class ArchExploreMultiQuad64SpConfig extends ArchExploreMultiBase(4, 64, false, "quad64_sp")

// Q = 12（D19）。§3.6 只要求重跑功能測試與 B4、C4、D2，都是 4 個陣列、雙 port，所以只需要這兩個
class ArchExploreMultiQuad16DpQ12Config extends ArchExploreMultiBase(4, 16, true, "quad16_dp_q12", 12)
class ArchExploreMultiQuad64DpQ12Config extends ArchExploreMultiBase(4, 64, true, "quad64_dp_q12", 12)

// 第二版，N = 256（D21）。quad16_dp_n256 只在 Mac 做功能測試，先抓多陣列的錯
class ArchExploreMultiQuad16DpN256Config extends ArchExploreMultiBase(4, 16, true, "quad16_dp_n256", n = 256)
class ArchExploreMultiOne64DpN256Config extends ArchExploreMultiBase(1, 64, true, "one64_dp_n256", n = 256)
class ArchExploreMultiQuad64DpN256Config extends ArchExploreMultiBase(4, 64, true, "quad64_dp_n256", n = 256)
class ArchExploreMultiQuad64SpN256Config extends ArchExploreMultiBase(4, 64, false, "quad64_sp_n256", n = 256)
class ArchExploreMultiQuad64DpN256Q12Config extends ArchExploreMultiBase(4, 64, true, "quad64_dp_n256_q12", 12, 256)
