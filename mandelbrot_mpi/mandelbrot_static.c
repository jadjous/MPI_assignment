#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <mpi.h>

#define WIDTH  640
#define HEIGHT 480
#define MAX_ITER 255

struct complex {
    double real;
    double imag;
};

int cal_pixel(struct complex c) {
    double zr = 0.0, zi = 0.0;
    int iter = 0;

    while (zr * zr + zi * zi <= 4.0 && iter < MAX_ITER) {
        double tmp = zr * zr - zi * zi + c.real;
        zi = 2.0 * zr * zi + c.imag;
        zr = tmp;
        iter++;
    }
    return iter;
}

void save_pgm(const char *filename, int image[HEIGHT][WIDTH]) {
    FILE *f = fopen(filename, "w");
    if (!f) {
        perror("fopen");
        return;
    }
    fprintf(f, "P2\n%d %d\n255\n", WIDTH, HEIGHT);
    for (int i = 0; i < HEIGHT; i++) {
        for (int j = 0; j < WIDTH; j++) {
            fprintf(f, "%d ", image[i][j]);
        }
        fprintf(f, "\n");
    }
    fclose(f);
}

int main(int argc, char *argv[]) {
    int rank, size;
    const int NTRIALS = 10;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 1) {
        if (rank == 0) {
            fprintf(stderr, "Need at least 1 process\n");
        }
        MPI_Finalize();
        return 1;
    }

    /* Compute row distribution for each rank */
    int rows_per_proc = HEIGHT / size;
    int remainder     = HEIGHT % size;

    int start_row, end_row;  // end_row is exclusive
    if (rank < remainder) {
        start_row = rank * (rows_per_proc + 1);
        end_row   = start_row + rows_per_proc + 1;
    } else {
        start_row = remainder * (rows_per_proc + 1) +
                    (rank - remainder) * rows_per_proc;
        end_row   = start_row + rows_per_proc;
    }
    int local_rows = end_row - start_row;

    /* Local buffer for this rank */
    int *local_image = (int *)malloc(local_rows * WIDTH * sizeof(int));
    if (!local_image) {
        fprintf(stderr, "Rank %d: failed to allocate local_image\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }

    /* Only root stores the full image for saving */
    int (*image)[WIDTH] = NULL;
    if (rank == 0) {
        image = (int (*)[WIDTH])malloc(HEIGHT * WIDTH * sizeof(int));
        if (!image) {
            fprintf(stderr, "Rank 0: failed to allocate image\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    double avg_time = 0.0;

    for (int t = 0; t < NTRIALS; t++) {
        MPI_Barrier(MPI_COMM_WORLD);
        double t_start = MPI_Wtime();

        /* Compute this rank's part of the image */
        struct complex c;
        for (int i = 0; i < local_rows; i++) {
            int global_i = start_row + i;
            for (int j = 0; j < WIDTH; j++) {
                c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
                c.imag = (global_i - HEIGHT / 2.0) * 4.0 / HEIGHT;
                local_image[i * WIDTH + j] = cal_pixel(c);
            }
        }

        /* Prepare recvcounts + displs on root for Gatherv */
        int *recvcounts = NULL;
        int *displs = NULL;
        if (rank == 0) {
            recvcounts = (int *)malloc(size * sizeof(int));
            displs     = (int *)malloc(size * sizeof(int));
            if (!recvcounts || !displs) {
                fprintf(stderr, "Rank 0: failed to allocate recvcounts/displs\n");
                MPI_Abort(MPI_COMM_WORLD, 1);
            }

            for (int r = 0; r < size; r++) {
                int rs, re;
                if (r < remainder) {
                    rs = r * (rows_per_proc + 1);
                    re = rs + rows_per_proc + 1;
                } else {
                    rs = remainder * (rows_per_proc + 1) +
                         (r - remainder) * rows_per_proc;
                    re = rs + rows_per_proc;
                }
                int lr = re - rs;
                recvcounts[r] = lr * WIDTH;
                displs[r]     = rs * WIDTH;
            }
        }

        /* Gather all local images into root */
        MPI_Gatherv(local_image, local_rows * WIDTH, MPI_INT,
                    (rank == 0 ? &image[0][0] : NULL),
                    recvcounts, displs, MPI_INT,
                    0, MPI_COMM_WORLD);

        if (rank == 0) {
            free(recvcounts);
            free(displs);
        }

        double t_end = MPI_Wtime();
        double local_time = t_end - t_start;

        /* Use max time across ranks as the parallel time */
        double max_time;
        MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE, MPI_MAX, 0,
                   MPI_COMM_WORLD);

        if (rank == 0) {
            printf("Trial %d parallel time (static): %f s\n", t + 1, max_time);
            avg_time += max_time;
        }
    }

    if (rank == 0) {
        avg_time /= NTRIALS;
        printf("Average parallel time (static) over %d trials: %f ms\n",
               NTRIALS, avg_time * 1000.0);
        /* Save image from last trial */
        save_pgm("mandelbrot_static.pgm", image);
        free(image);
    }

    free(local_image);
    MPI_Finalize();
    return 0;
}
