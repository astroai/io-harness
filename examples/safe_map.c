/* Read through a mapping without dying when another program cuts the file off.
 *
 * The kernel sends SIGBUS to whoever touches a page of a mapping that lies behind the end of the file. The handler here
 * puts empty pages in the place of the lost ones and marks the mapping. The interrupted copy goes on with zeros, and the
 * reader looks at the mark afterwards and gives an error instead of the numbers. No jump out of the handler is needed, so
 * it is safe below Rust and C++. What the handler calls, mmap and atomics, may be called in a handler on Linux.
 *
 * There is no signal for the rest of the last page of the file, which is just full of zeros after a cut. So the reader
 * also asks for the size of the file afterwards, which takes less than a microsecond.
 *
 * Rules: a mapping is taken off the list only when nobody reads it any more, and a marked one is never read again.
 * PyTorch puts its own handler for SIGBUS into the workers of a DataLoader, after ours. So `guard` looks whether ours is
 * still in place, and has to be called at each open, or before each request.
 *
 *     gcc -O2 -pthread -o safe_map safe_map.c && ./safe_map FILE BYTES_OF_A_ROW ROWS BYTES_OF_A_PART
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { MOST = 1024 };
typedef struct { _Atomic uintptr_t begin; _Atomic size_t size; atomic_int cut; } Range;
static Range ranges[MOST];
static struct sigaction before;

static void on_bus_error(int number, siginfo_t *info, void *context) {
    int saved = errno;
    uintptr_t at = (uintptr_t)info->si_addr, page = at & ~(uintptr_t)4095;
    for (int i = 0; i < MOST; i++) {
        uintptr_t begin = atomic_load(&ranges[i].begin);
        size_t size = atomic_load(&ranges[i].size);
        if (!begin || at < begin || at >= begin + size) continue;
        atomic_store(&ranges[i].cut, 1);
        /* All pages from here to the end at once, so that there is one signal and not one for each page. */
        if (mmap((void *)page, begin + size - page, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) != MAP_FAILED) {
            errno = saved;
            return;
        }
    }
    /* Not ours: whoever was there before decides, or the default, which ends the process when the access is repeated. */
    if (before.sa_flags & SA_SIGINFO) before.sa_sigaction(number, info, context);
    else if (before.sa_handler != SIG_DFL && before.sa_handler != SIG_IGN) before.sa_handler(number);
    else signal(SIGBUS, SIG_DFL);
    errno = saved;
}

static void guard(void) {
    struct sigaction now, ours = {.sa_sigaction = on_bus_error, .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER};
    sigaction(SIGBUS, NULL, &now);
    if ((now.sa_flags & SA_SIGINFO) && now.sa_sigaction == on_bus_error) return;
    before = now;
    sigaction(SIGBUS, &ours, NULL);
}

static Range *map(int file, size_t size) {
    guard();
    void *begin = mmap(NULL, (size + 4095) & ~(size_t)4095, PROT_READ, MAP_SHARED, file, 0);
    if (begin == MAP_FAILED) return NULL;
    for (int i = 0; i < MOST; i++) {
        uintptr_t none = 0;
        if (atomic_compare_exchange_strong(&ranges[i].begin, &none, (uintptr_t)begin)) {
            atomic_store(&ranges[i].cut, 0);
            atomic_store(&ranges[i].size, (size + 4095) & ~(size_t)4095);
            return &ranges[i];
        }
    }
    munmap(begin, size);
    return NULL;
}

static void unmap(Range *range) {
    void *begin = (void *)atomic_load(&range->begin);
    size_t size = atomic_load(&range->size);
    atomic_store(&range->size, 0);
    atomic_store(&range->begin, 0);
    munmap(begin, size);
}

/* Copy parts of rows. 0, or -1 when the file was cut off. */
static int copy(int file, size_t whole, Range *range, char *to, size_t at, size_t row, size_t rows, size_t part) {
    const char *from = (const char *)atomic_load(&range->begin) + at;
    for (size_t i = 0; i < rows; i++) memcpy(to + i * part, from + i * row, part);
    struct stat now;
    return atomic_load(&range->cut) || fstat(file, &now) || (size_t)now.st_size < whole ? -1 : 0;
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec / 1e3;
}

int main(int count, char **words) {
    if (count < 5) return 2;
    int file = open(words[1], O_RDONLY);
    struct stat about;
    fstat(file, &about);
    size_t row = atol(words[2]), rows = atol(words[3]), part = atol(words[4]);
    char *to = malloc(rows * part + 4096);
    size_t room = about.st_size - rows * row;
    for (int way = 0; way < 2; way++) {
        double all = 0;
        for (int file_number = 0; file_number < 20; file_number++) { /* open, 200 cutouts */
            srand(file_number);
            double start = now();
            Range *range = way ? map(file, about.st_size) : NULL;
            for (int n = 0; n < 200; n++) {
                size_t at = ((size_t)rand() * 4096) % room;
                if (way && copy(file, about.st_size, range, to, at, row, rows, part)) return 1;
                for (size_t i = 0; !way && i < rows; i++)
                    if (pread(file, to + i * part, part, at + i * row) != (ssize_t)part) return 1;
            }
            if (way) unmap(range);
            all += now() - start;
        }
        printf("%-34s %6.2f ms for 200 cutouts\n", way ? "a mapping with the handler" : "pread for each row", all / 20e3);
    }
    char name[] = "/tmp/safe-map-XXXXXX";
    int cut = mkstemp(name);
    if (ftruncate(cut, 1 << 22)) return 1;
    Range *range = map(cut, 1 << 22);
    int whole = copy(cut, 1 << 22, range, to, 0, 40000, 100, 100);
    if (ftruncate(cut, (1 << 22) - 200)) return 1;
    int bit = copy(cut, 1 << 22, range, to, (1 << 22) - 100, 0, 1, 100);
    if (ftruncate(cut, 1 << 16)) return 1;
    int lost = copy(cut, 1 << 22, range, to, 0, 40000, 100, 100);
    printf("whole file: %d, a bit cut off: %d, most cut off: %d, and still alive\n", whole, bit, lost);
    unmap(range);
    unlink(name);
    return !(whole == 0 && bit == -1 && lost == -1);
}
