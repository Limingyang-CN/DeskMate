# ============================================================
#  Find-Jetson.ps1
#  在 DHCP 动态 IP 的校园网里定位 Jetson Nano
#
#  策略（从快到慢，命中即停）：
#    1. 试上次成功的 IP（秒出）
#    2. 试 Windows 邻居缓存里的同网段地址
#    3. 分块扫描整个 /16 的 22 端口（约 30-60 秒）
#  找到后用 SSH banner 二次确认，避免认错设备。
# ============================================================

$ErrorActionPreference = 'SilentlyContinue'
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$CacheFile = Join-Path $ScriptDir '.jetson_ip'
$SshUser   = 'jetson'

# ---------- 自动探测网段前缀 ----------
# 取非回环、非 169.254 网卡的 IPv4 前两段，例如 172.30.79.232 -> "172.30"
$Prefix = ''
$cand = Get-NetIPAddress -AddressFamily IPv4 |
        Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } |
        Sort-Object -Property @{Expression = { if ($_.InterfaceAlias -like '*WLAN*') { 0 } else { 1 } }}
if ($cand) {
    $p = $cand[0].IPAddress.Split('.')
    $Prefix = "$($p[0]).$($p[1])"
}
if (-not $Prefix) { $Prefix = '172.30' }

Add-Type -TypeDefinition @'
using System;
using System.Net.Sockets;
using System.Text;
using System.Collections.Concurrent;
using System.Threading;
using System.Threading.Tasks;

public class JetScan {
    public static void Tune() {
        int w, io;
        ThreadPool.GetMinThreads(out w, out io);
        ThreadPool.SetMinThreads(1024, io);
    }

    public static bool Probe(string ip, int timeoutMs) {
        Socket sock = new Socket(AddressFamily.InterNetwork, SocketType.Stream, ProtocolType.Tcp);
        try {
            IAsyncResult ar = sock.BeginConnect(ip, 22, null, null);
            if (ar.AsyncWaitHandle.WaitOne(timeoutMs)) {
                sock.EndConnect(ar);
                return true;
            }
        } catch { }
        finally { try { sock.Close(); } catch { } }
        return false;
    }

    public static string Banner(string ip, int timeoutMs) {
        try {
            using (TcpClient c = new TcpClient()) {
                IAsyncResult ar = c.BeginConnect(ip, 22, null, null);
                if (!ar.AsyncWaitHandle.WaitOne(timeoutMs)) return "";
                c.EndConnect(ar);
                c.ReceiveTimeout = timeoutMs;
                NetworkStream s = c.GetStream();
                byte[] buf = new byte[128];
                int n = s.Read(buf, 0, buf.Length);
                if (n <= 0) return "";
                return Encoding.ASCII.GetString(buf, 0, n).Trim();
            }
        } catch { return ""; }
    }

    public static string Scan(string prefix, int thirdFrom, int thirdTo, int timeoutMs, int conc) {
        ConcurrentBag<string> hits = new ConcurrentBag<string>();
        ParallelOptions opts = new ParallelOptions();
        opts.MaxDegreeOfParallelism = conc;
        int n = (thirdTo - thirdFrom + 1) * 256;
        Parallel.For(0, n, opts, delegate(int i) {
            string ip = prefix + "." + (thirdFrom + i / 256).ToString() + "." + (i % 256).ToString();
            if (Probe(ip, timeoutMs)) hits.Add(ip);
        });
        return string.Join(",", hits.ToArray());
    }
}
'@

[JetScan]::Tune()

function Test-Ssh([string]$ip) {
    if (-not $ip) { return $false }
    $b = [JetScan]::Banner($ip, 600)
    return ($b -like 'SSH-2.0*')
}

Write-Host ""
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ("  查找 Jetson Nano    网段 {0}.0.0/16" -f $Prefix) -ForegroundColor Cyan
Write-Host "==============================================" -ForegroundColor Cyan
Write-Host ""

$found = ""

# ---------- 步骤 1：上次的 IP ----------
$last = ""
if (Test-Path $CacheFile) { $last = (Get-Content $CacheFile -Raw).Trim() }
if ($last) {
    Write-Host ("[1/3] 试上次的地址 {0} ..." -f $last) -NoNewline
    if (Test-Ssh $last) {
        Write-Host "  命中" -ForegroundColor Green
        $found = $last
    } else {
        Write-Host "  已失效" -ForegroundColor DarkGray
    }
} else {
    Write-Host "[1/3] 无缓存记录，跳过" -ForegroundColor DarkGray
}

# ---------- 步骤 2：邻居缓存 ----------
if (-not $found) {
    Write-Host "[2/3] 查本机邻居缓存 ..." -NoNewline
    $cached = @()
    foreach ($line in (arp -a) 2>$null) {
        if ($line -match "($Prefix\.\d+\.\d+)\s+[0-9a-fA-F-]{17}") { $cached += $matches[1] }
    }
    $cached = @($cached | Select-Object -Unique)
    $hit = $null
    foreach ($ip in $cached) { if (Test-Ssh $ip) { $hit = $ip; break } }
    if ($hit) {
        Write-Host ("  命中 {0}" -f $hit) -ForegroundColor Green
        $found = $hit
    } else {
        Write-Host ("  {0} 个地址均不是" -f $cached.Count) -ForegroundColor DarkGray
    }
}

# ---------- 步骤 3：扫网段 ----------
if (-not $found) {
    Write-Host ("[3/3] 扫描 {0}.0.0/16 的 22 端口（30-60 秒）" -f $Prefix)
    $all = @()
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    for ($t = 0; $t -le 255; $t += 16) {
        $t2 = [Math]::Min($t + 15, 255)
        $r = [JetScan]::Scan($Prefix, $t, $t2, 280, 500)
        if ($r) { $all += $r.Split(',') }
        $pct = [int](100 * ($t2 + 1) / 256)
        $bar = ('#' * [int]($pct / 2)).PadRight(50)
        Write-Host ("`r   [{0}] {1,3}%   {2:N1}s" -f $bar, $pct, $sw.Elapsed.TotalSeconds) -NoNewline
    }
    Write-Host ""
    $sw.Stop()
    $all = @($all | Select-Object -Unique)
    Write-Host ("   开放 22 端口：{0} 个，耗时 {1:N1}s" -f $all.Count, $sw.Elapsed.TotalSeconds) -ForegroundColor DarkGray
    foreach ($ip in $all) {
        $b = [JetScan]::Banner($ip, 600)
        if ($b -match 'Ubuntu') { $tag = 'Ubuntu / Jetson' }
        elseif ($b) { $tag = $b.Split(' ')[0] }
        else { $tag = '?' }
        Write-Host ("   - {0}   {1}" -f $ip, $tag) -ForegroundColor Gray
    }
    foreach ($ip in $all) {
        $b = [JetScan]::Banner($ip, 600)
        if ($b -match 'Ubuntu') { $found = $ip; break }
    }
    if (-not $found -and $all.Count -eq 1) { $found = $all[0] }
    if (-not $found -and $all.Count -gt 1) {
        Write-Host ""
        Write-Host "有多个设备开放 22 端口，无法自动判断。" -ForegroundColor Yellow
        Write-Host ("请手动试：ssh {0}@<IP>" -f $SshUser) -ForegroundColor Yellow
    }
}

# ---------- 结果 ----------
Write-Host ""
if ($found) {
    $found | Out-File -FilePath $CacheFile -Encoding ASCII -NoNewline
    Write-Host "==============================================" -ForegroundColor Green
    Write-Host ("  找到板子： {0}" -f $found) -ForegroundColor Green
    Write-Host "==============================================" -ForegroundColor Green
    Write-Host ""
    Write-Host ("  网页监视器： http://{0}:8080" -f $found) -ForegroundColor Cyan
    Write-Host ("  SSH 登录：   ssh {0}@{1}" -f $SshUser, $found) -ForegroundColor Cyan
    Write-Host ""
    $ans = Read-Host "现在打开 SSH 会话吗？(Y/n)"
    if ($ans -ne 'n') {
        Write-Host ""
        Write-Host "连接中 ... 输入 exit 退出" -ForegroundColor DarkGray
        ssh -o StrictHostKeyChecking=accept-new "$SshUser@$found"
    }
} else {
    Write-Host "没找到板子。请检查：" -ForegroundColor Red
    Write-Host "  1. 板子是否已开机（等 60 秒再试）"
    Write-Host "  2. 板子是否连的同一个 WiFi"
    Write-Host ("  3. 自动识别的网段 {0} 是否正确" -f $Prefix)
    Write-Host ""
}
