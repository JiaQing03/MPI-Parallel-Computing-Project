#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(int argc, char *argv[]) {
int rank, size;
int problem_sizes[] = {200, 400, 600, 800};
int num_problems = 4;

MPI_Init(&argc, &argv);
MPI_Comm_rank(MPI_COMM_WORLD, &rank);
MPI_Comm_size(MPI_COMM_WORLD, &size);

for (int k = 0; k < num_problems; k++) {
    int p = problem_sizes[k];

    if (p % size != 0) {
        if (rank == 0) {
            printf("Problem size %d is not divisible by number of processes %d\n", p, size);
        }
        continue;
    }

    int count = p / size;

    // Dynamically allocate memory
    double *sendbuf = (double *)malloc(count * sizeof(double));
    double *recvbuf = NULL;
    if (rank == 0) {
        recvbuf = (double *)malloc(p * sizeof(double));
    }

    double stime = MPI_Wtime();  // Start timing

    // Compute local Fibonacci numbers using Binet's formula
    double sqrt5 = sqrt(5);
    double phi = (1 + sqrt5) / 2;
    double psi = (1 - sqrt5) / 2;

    for (int i = 0; i < count; i++) {
        int index = rank * count + i;
        sendbuf[i] = (1.0 / sqrt5) * (pow(phi, index + 1) - pow(psi, index + 1));
    }

    // Gather all results at rank 0
    MPI_Gather(sendbuf, count, MPI_DOUBLE, recvbuf, count, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    double etime = MPI_Wtime();  // End timing

    if (rank == 0) {
        double elapsed_ms = (etime - stime) * 1000.0;
        printf("\nRank %d\nTotal processes: %d\nProblem size: %d\nExecution time: %.3f milliseconds\n", rank, size, p, elapsed_ms);

        printf("First 5 Fibonacci numbers: ");
        for (int i = 0; i < 5 && i < p; i++) {
            printf("%.0f ", recvbuf[i]);
        }
        printf("\n");

        printf("Last 5 Fibonacci numbers: ");
        for (int i = p - 5; i < p; i++) {
            if (i >= 0) {
                printf("%.0f ", recvbuf[i]);
            }
        }
        printf("\n");
    }

    // Free dynamically allocated memory
    free(sendbuf);
    if (rank == 0) {
        free(recvbuf);
    }
}

MPI_Finalize();

}
