/* ledpwm.c —— 高精度软件 PWM 守护进程
 *
 * 为什么需要它：
 *   Python 线程受 GIL 与系统调度影响，被唤醒的延迟常在 0.5–5 ms。
 *   100 Hz 的 PWM 周期只有 10 ms，这点抖动就会让占空比失真，
 *   表现为灯光明暗跳变（肉眼看到的就是"卡顿"）。
 *   C 里没有 GIL，clock_nanosleep 的精度约几十微秒，
 *   而且用 TIMER_ABSTIME 按绝对时刻唤醒，不会累积漂移。
 *
 * 与主程序的分工：
 *   Python 只往 /dev/shm/led_duty 写一个 0.0–1.0 的数（内存文件，微秒级）。
 *   本进程负责把它变成方波。主程序崩溃或重启都不影响灯的当前状态，
 *   本进程被杀掉时也会把引脚拉低再退出。
 *
 * 编译：
 *   gcc -O2 -o ledpwm ledpwm.c
 *
 * 运行（需要 root，因为要写 sysfs）：
 *   ./ledpwm            # 默认 GPIO79（Pin 12），100 Hz
 *   ./ledpwm 79 120     # 指定引脚与频率
 */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <pwd.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define DUTY_FILE   "/dev/shm/led_duty"
#define GPIO_EXPORT "/sys/class/gpio/export"

static volatile sig_atomic_t g_running = 1;

static void on_signal(int sig) {
    (void)sig;
    g_running = 0;
}

static void add_ns(struct timespec *ts, long ns) {
    ts->tv_nsec += ns;
    while (ts->tv_nsec >= 1000000000L) {
        ts->tv_nsec -= 1000000000L;
        ts->tv_sec += 1;
    }
}

/* 导出 GPIO 并设为输出。重复 export 会返回 EBUSY，忽略即可。 */
static int setup_gpio(int gpio) {
    char path[64];
    char num[8];

    int fd = open(GPIO_EXPORT, O_WRONLY);
    if (fd >= 0) {
        int n = snprintf(num, sizeof(num), "%d", gpio);
        (void)write(fd, num, n);
        close(fd);
    }

    snprintf(path, sizeof(path), "/sys/class/gpio/gpio%d/direction", gpio);
    fd = open(path, O_WRONLY);
    if (fd < 0) {
        fprintf(stderr, "打不开 %s，GPIO %d 导出失败\n", path, gpio);
        return -1;
    }
    (void)write(fd, "out", 3);
    close(fd);
    return 0;
}

/* 从共享文件读亮度；读不到就当作 0（灭），这是最安全的方向 */
static double read_duty(void) {
    char buf[32];
    int fd = open(DUTY_FILE, O_RDONLY);
    if (fd < 0) return 0.0;
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0.0;
    buf[n] = '\0';

    double v = atof(buf);
    if (v < 0.0) v = 0.0;
    if (v > 1.0) v = 1.0;
    return v;
}

int main(int argc, char **argv) {
    int gpio = (argc > 1) ? atoi(argv[1]) : 79;
    int freq = (argc > 2) ? atoi(argv[2]) : 100;
    if (freq < 10 || freq > 2000) {
        fprintf(stderr, "频率应在 10–2000 Hz 之间\n");
        return 2;
    }

    char value_path[64];
    snprintf(value_path, sizeof(value_path), "/sys/class/gpio/gpio%d/value", gpio);

    if (setup_gpio(gpio) != 0) return 1;

    int fd = open(value_path, O_WRONLY);
    if (fd < 0) {
        fprintf(stderr, "打不开 %s\n", value_path);
        return 1;
    }

    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);

    const long period_ns = 1000000000L / freq;

    /* 先把亮度文件准备好，避免主程序还没写时读到不存在。
     * 属主改成 jetson（uid 1000）：/dev/shm 带 sticky bit，普通用户
     * 无法覆盖 root 建的文件，只有把属主让出去，主程序才能用
     * "写临时文件 + rename" 的原子方式更新亮度，避免读到半个数字。 */
    int tf = open(DUTY_FILE, O_WRONLY | O_CREAT, 0666);
    if (tf >= 0) close(tf);
    chmod(DUTY_FILE, 0666);
    {
        struct passwd *pw = getpwnam("jetson");
        if (pw != NULL) {
            (void)chown(DUTY_FILE, pw->pw_uid, pw->pw_gid);
        }
    }

    fprintf(stderr, "ledpwm 就绪：GPIO%d，%d Hz，周期 %ld ns\n", gpio, freq, period_ns);

    struct timespec next;
    clock_gettime(CLOCK_MONOTONIC, &next);

    while (g_running) {
        double duty = read_duty();
        long high = (long)((double)period_ns * duty);
        if (high < 0) high = 0;
        if (high > period_ns) high = period_ns;

        if (high == 0) {
            /* 全灭：整周期保持低电平，不产生任何毛刺 */
            if (write(fd, "0", 1) != 1) break;
            add_ns(&next, period_ns);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        } else if (high == period_ns) {
            /* 全亮：整周期保持高电平 */
            if (write(fd, "1", 1) != 1) break;
            add_ns(&next, period_ns);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        } else {
            if (write(fd, "1", 1) != 1) break;
            add_ns(&next, high);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
            if (write(fd, "0", 1) != 1) break;
            add_ns(&next, period_ns - high);
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, NULL);
        }
    }

    /* 退出前务必拉低，否则引脚悬空会让 MOS 常通 */
    (void)write(fd, "0", 1);
    close(fd);
    fprintf(stderr, "ledpwm 退出，引脚已拉低\n");
    return 0;
}
