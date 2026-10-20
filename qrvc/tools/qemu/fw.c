/* qrvc trap-and-emulate firmware.
 *
 * The compiled qrvc program runs natively on the RISC-V core.  Every custom quantum
 * instruction raises an illegal-instruction exception; the handler forwards it over the
 * UART to a host bridge (tools/qemu_run.py), which applies it to a quantum simulator and
 * answers with an optional register write-back (measurement results).
 *
 * Line protocol (ASCII, one line per message):
 *   fw -> host  "READY"                         after boot
 *   host -> fw  "S"                             run one shot      "X" power off
 *   fw -> host  "Q wwwwwwww aaaaaaaa bbbbbbbb"  trapped word, x[rs1], x[rs2]
 *   host -> fw  "rrvvvvvvvv"                    write value v to register r (r = 00: none)
 *   fw -> host  "D <c0 c1 ... cN-1>"            classical bits after the shot
 *   fw -> host  "E cause mepc tval"             unexpected exception (fatal)
 *
 * Board-specific parts: UART_BASE / UART_STRIDE and poweroff().  Built with -DBOARD_MON for a
 * real board (tools/board/vega_board.py): the program is started by the vegamon loader and
 * returns to it instead of powering off.  Everything else is portable RV32IM + Zicsr.
 */
#include <stdint.h>

#ifndef UART_BASE
#define UART_BASE 0x10000000u   /* QEMU 'virt' ns16550a */
#endif
#ifndef UART_STRIDE
#define UART_STRIDE 1           /* bytes between registers: 1 on QEMU, 4 on THEJAS32 (ARIES) */
#endif
#define REG8(off) (*(volatile uint8_t *)(UART_BASE + (off) * UART_STRIDE))
#define UART_THR 0
#define UART_RBR 0
#define UART_LSR 5
#define LSR_DR   0x01
#define LSR_THRE 0x20

#ifndef NCBITS
#define NCBITS 0
#endif
#if NCBITS > 0
extern volatile uint8_t __qrvc_cbits[];
#endif

void run_program(void);

static void putc_(char c) {
    while (!(REG8(UART_LSR) & LSR_THRE)) {}
    REG8(UART_THR) = (uint8_t)c;
}
static void puts_(const char *s) { while (*s) putc_(*s++); }
static char getc_(void) {
    while (!(REG8(UART_LSR) & LSR_DR)) {}
    return (char)REG8(UART_RBR);
}
static void puthex(uint32_t v) {
    for (int i = 28; i >= 0; i -= 4) putc_("0123456789abcdef"[(v >> i) & 15]);
}
static int hexval(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}
static int readline(char *buf, int max) {
    int n = 0;
    for (;;) {
        char c = getc_();
        if (c == '\r') continue;
        if (c == '\n') break;
        if (n < max - 1) buf[n++] = c;
    }
    buf[n] = 0;
    return n;
}

#ifdef BOARD_MON
extern void (*__mon_return)(uint32_t);           /* saved by crt.S: back to the vegamon loader */
static void poweroff(uint32_t code) { __mon_return(code); for (;;) {} }
#else
static void poweroff(uint32_t code) {
    (void)code;
    *(volatile uint32_t *)0x100000u = 0x5555;   /* QEMU 'virt' sifive_test finisher */
    for (;;) {}
}
#endif

static inline uint32_t csr_mcause(void) { uint32_t v; __asm__ volatile("csrr %0, mcause" : "=r"(v)); return v; }
static inline uint32_t csr_mepc(void)   { uint32_t v; __asm__ volatile("csrr %0, mepc" : "=r"(v)); return v; }
static inline uint32_t csr_mtval(void)  { uint32_t v; __asm__ volatile("csrr %0, mtval" : "=r"(v)); return v; }
static inline void csr_set_mepc(uint32_t v) { __asm__ volatile("csrw mepc, %0" :: "r"(v)); }

void trap_handler(uint32_t *frame) {
    uint32_t cause = csr_mcause(), epc = csr_mepc(), w, next;
    if (cause == 2) {                       /* the quantum instruction itself trapped (illegal instruction) */
        w = *(volatile uint32_t *)epc;      /* read the word itself (mtval may be 0 on some cores) */
        next = epc + 4;
    } else if (cause == 11) {               /* ecall mode: 'ecall' followed by the quantum instruction word, */
        w = *(volatile uint32_t *)(epc + 4); /* for cores that silently ignore custom opcodes (VEGA ET1031) */
        next = epc + 8;
    } else {
        puts_("E "); puthex(cause); putc_(' '); puthex(epc); putc_(' '); puthex(csr_mtval()); putc_('\n');
        poweroff(1);
        return;
    }
    uint32_t rs1 = (w >> 15) & 31, rs2 = (w >> 20) & 31;
    puts_("Q "); puthex(w);
    putc_(' '); puthex(rs1 ? frame[rs1] : 0);
    putc_(' '); puthex(rs2 ? frame[rs2] : 0);
    putc_('\n');
    char buf[32];
    readline(buf, sizeof buf);
    uint32_t rd = 0, val = 0;
    for (int i = 0; i < 2; i++) rd = rd * 16 + (uint32_t)hexval(buf[i]);
    for (int i = 2; i < 10; i++) val = val * 16 + (uint32_t)hexval(buf[i]);
    if (rd && rd < 32) frame[rd] = val;
    csr_set_mepc(next);
}

int main(void) {
    char buf[16];
    puts_("READY\n");
    for (;;) {
        readline(buf, sizeof buf);
        if (buf[0] == 'X') poweroff(0);
        if (buf[0] != 'S') continue;
#if NCBITS > 0
        for (int i = 0; i < NCBITS; i++) __qrvc_cbits[i] = 0;
#endif
        run_program();
        puts_("D ");
#if NCBITS > 0
        for (int i = 0; i < NCBITS; i++) putc_((__qrvc_cbits[i] & 1) ? '1' : '0');
#endif
        putc_('\n');
    }
}
