#ifndef __IBMF_T0_FAST_H_INCLUDED__
#define __IBMF_T0_FAST_H_INCLUDED__

/**
 * @file IBMF_T0_fast.h
 * @brief Zero-temperature IBMF iteration with the graph stored in contiguous arrays.
 *
 * Same equations, stopping rules, seeds and output as IBMF_LV_sequential.cpp at T=0
 * (IBMF_common.h + IBMF_convergence_T0_seq.h), with three differences in the implementation:
 *
 * 1) The graph is stored in compressed sparse row form: the neighbours of i are
 *    neigh[start[i]] ... neigh[start[i+1]-1], with couplings a[k] (effect of neigh[k] on i).
 *    Abundances, fields and convergence flags are separate contiguous arrays.
 *
 * 2) The random regular graph and the random update sequence are drawn with the same calls to
 *    the random number generator as the old program, but the removal of a drawn element uses a
 *    Fenwick tree (O(log n)) instead of vector::erase (O(n)). The graphs and the sequences are
 *    therefore identical to those of the old program, and their construction costs O(N log N)
 *    instead of O(N^2).
 *
 * 3) The species can be updated in index order (--order index, default) or in the random order
 *    of the old program (--order random). With --order random and the same compiler flags, every
 *    run reproduces the corresponding run of the old program (same sweeps, same fixed point).
 *    In index order the update sequence does not depend on seed_seq.
 *    For N >= 2^17 the abundances of the neighbours of the node PREFETCH_DIST positions ahead
 *    are prefetched; this changes the cost, not the results.
 *
 * Output (one line per printed run, as print_results_short of the old program, plus columns 12-13):
 *   iter  conv  <n>  std  #unconverged  #dead  seed_graph  seed_seq  seed_init  same_fp  elapsed(s)
 *   max_n  max_n_half
 * conv is 1 (converged), 0 (max_iter reached) or "diverges". std = sqrt(|<n^2>-<n>^2|/N), as before.
 * max_n is the maximum abundance at the end of the run; max_n_half is the maximum abundance after
 * sweep floor(iter/2) (0 if iter < 2). Their ratio distinguishes a growing state from a bounded one.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <chrono>
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>

using namespace std;

typedef int32_t idx_t;   // node index; N < 2^31


void init_ran(gsl_rng * &r, unsigned long s){
    const gsl_rng_type * T;
    gsl_rng_env_setup();
    T = gsl_rng_default;
    r = gsl_rng_alloc(T);
    gsl_rng_set(r, s);
}


/**
 * @brief List of n elements 0..n-1 from which elements are removed; gives the k-th remaining
 * element in O(log n). Replaces the vector::erase of the old program with the same result.
 */
class Remaining_list {
    vector<int32_t> tree;   // Fenwick tree of the indicator of the remaining elements
    long n, top;
public:
    Remaining_list(long n_) : tree(n_ + 1, 0), n(n_) {
        for (long i = 1; i <= n; i++){
            tree[i] += 1;
            long j = i + (i & -i);
            if (j <= n) tree[j] += tree[i];
        }
        top = 1;
        while (2 * top <= n) top *= 2;
    }
    // index of the k-th remaining element (k = 0, 1, ...)
    long kth(long k) const {
        long pos = 0;
        for (long step = top; step > 0; step >>= 1){
            if (pos + step <= n && tree[pos + step] <= k){
                pos += step;
                k -= tree[pos];
            }
        }
        return pos;
    }
    void remove(long idx){
        for (long j = idx + 1; j <= n; j += j & -j) tree[j]--;
    }
};


struct Graph {
    long N;
    vector<long> start;     // size N+1
    vector<idx_t> neigh;    // neighbours, node after node
    vector<double> a;       // a[k]: coupling of neigh[k] on the node (links_in of the old program)
};


struct State {
    vector<double> av;              // abundances
    vector<double> field;           // field of each node at its last update
    vector<double> av_prev;         // previous fixed point
    vector<unsigned char> conv;     // |change| < tol at the last update
    vector<idx_t> sequence;         // update sequence (only for --order random)
    vector<double> max_hist;        // max_hist[t]: maximum abundance after sweep t+1
    void resize(long N){
        av.assign(N, 0.0);
        field.assign(N, 0.0);
        av_prev.assign(N, 0.0);
        conv.assign(N, 0);
    }
};


/**
 * @brief Random regular graph: same draws, same order of neighbours and same couplings as
 * init_graph_inside_RRG of IBMF_common.h.
 */
void init_graph_inside_RRG(Graph &g, long N, int c, double eps, double mu, double sigma, gsl_rng *r){
    if (N * c % 2 != 0){
        cerr << "N*c must be even to create a random regular graph" << endl;
        exit(1);
    }
    if (N * c >= 2147483647L){
        cerr << "N*c too large for 32-bit indices" << endl;
        exit(1);
    }
    long M = N * c / 2;
    g.N = N;
    g.start.resize(N + 1);
    for (long i = 0; i <= N; i++) g.start[i] = i * c;
    g.neigh.assign(N * c, 0);
    g.a.assign(N * c, 0.0);
    vector<int> deg(N);

    auto add_edge = [&](long i, long j){
        double aij = mu + gsl_ran_gaussian(r, sigma);
        double aji;
        if (gsl_rng_uniform_pos(r) < eps){
            aji = aij;
        }else{
            aji = mu + gsl_ran_gaussian(r, sigma);
        }
        g.neigh[i * c + deg[i]] = j;
        g.a[i * c + deg[i]] = aji;
        deg[i]++;
        g.neigh[j * c + deg[j]] = i;
        g.a[j * c + deg[j]] = aij;
        deg[j]++;
    };

    bool success = false;
    while (!success){
        std::fill(deg.begin(), deg.end(), 0);
        Remaining_list copies(N * c);   // stub s belongs to node s / c
        long size = N * c;
        long pos_i, pos_j, s_i, s_j, i, j;
        for (long e = 0; e < M - 1; e++){
            pos_i = gsl_rng_uniform_int(r, size);
            s_i = copies.kth(pos_i);
            i = s_i / c;
            copies.remove(s_i);
            size--;
            pos_j = gsl_rng_uniform_int(r, size);
            s_j = copies.kth(pos_j);
            j = s_j / c;
            while (j == i){
                pos_j = gsl_rng_uniform_int(r, size);
                s_j = copies.kth(pos_j);
                j = s_j / c;
            }
            copies.remove(s_j);
            size--;
            add_edge(i, j);
        }
        i = copies.kth(0) / c;
        j = copies.kth(1) / c;
        if (i != j){
            success = true;
            add_edge(i, j);
        }
    }
}


/**
 * @brief Erdos-Renyi graph with independent couplings, as init_graph_inside_RGER_full_asym.
 */
void init_graph_inside_RGER_full_asym(Graph &g, long N, double c, double mu, double sigma, gsl_rng *r){
    g.N = N;
    g.start.assign(N + 1, 0);
    g.neigh.clear();
    g.a.clear();
    for (long i = 0; i < N; i++){
        for (long j = 0; j < N; j++){
            if (j == i) continue;
            if (gsl_rng_uniform(r) < c / N){
                g.neigh.push_back(j);
                g.a.push_back(mu + gsl_ran_gaussian(r, sigma));
            }
        }
        g.start[i + 1] = g.neigh.size();
    }
}


/**
 * @brief Graph from standard input: "N M" and M lines "i j aij aji", as init_graph_from_input
 * (or init_graph_from_input_inverse if inverse is true).
 */
void init_graph_from_input(Graph &g, long &N, bool inverse){
    long M;
    if (scanf("%ld %ld", &N, &M) != 2){
        cerr << "Could not read N M from standard input" << endl;
        exit(1);
    }
    vector<vector<idx_t>> ng(N);
    vector<vector<double>> lk(N);
    long i, j;
    double aij, aji;
    for (long e = 0; e < M; e++){
        if (scanf("%ld %ld %lf %lf", &i, &j, &aij, &aji) != 4){
            cerr << "Could not read edge " << e << endl;
            exit(1);
        }
        ng[i].push_back(j);
        ng[j].push_back(i);
        lk[i].push_back(inverse ? aij : aji);
        lk[j].push_back(inverse ? aji : aij);
    }
    g.N = N;
    g.start.assign(N + 1, 0);
    g.neigh.clear();
    g.a.clear();
    for (long k = 0; k < N; k++){
        g.neigh.insert(g.neigh.end(), ng[k].begin(), ng[k].end());
        g.a.insert(g.a.end(), lk[k].begin(), lk[k].end());
        g.start[k + 1] = g.neigh.size();
    }
}


/**
 * @brief Random update sequence: same as produce_random_seq of IBMF_common.h.
 */
void produce_random_seq(unsigned long seed_seq, long N, vector<idx_t> &sequence){
    gsl_rng * r;
    init_ran(r, seed_seq);
    sequence.resize(N);
    Remaining_list elements(N);
    long pos, k;
    for (long i = 0; i < N; i++){
        pos = gsl_rng_uniform_int(r, N - i);
        k = elements.kth(pos);
        sequence[i] = k;
        elements.remove(k);
    }
    gsl_rng_free(r);
}


void init_avgs(State &s, long N, double avn_0, bool random_init, double dn, unsigned long id_0){
    if (random_init){
        gsl_rng * r;
        init_ran(r, id_0);
        double n_i;
        for (long i = 0; i < N; i++){
            n_i = avn_0 - dn + 2 * dn * gsl_rng_uniform(r);
            if (n_i < 0){
                n_i = 0;
            }
            s.av[i] = n_i;
        }
        gsl_rng_free(r);
    }else{
        for (long i = 0; i < N; i++){
            s.av[i] = avn_0;
        }
    }
}


/// field h_i = 1 - sum_j a_ij n_j (same order of the sum as field_in of the old program)
inline double field_in(const Graph &g, const double *av, long i){
    double sum = 0;
    for (long k = g.start[i]; k < g.start[i + 1]; k++){
        sum += g.a[k] * av[g.neigh[k]];
    }
    return 1 - sum;
}


/**
 * @brief One sweep: n_i <- damping * max(0, h_i) + (1 - damping) * n_i, sequentially.
 * @return maximum change of an abundance, or NaN if an abundance is nan or inf.
 */
const long PREFETCH_DIST = 16;        // nodes ahead whose neighbours are prefetched
const long PREFETCH_MIN_N = 1L << 17; // prefetch only when the abundances do not fit in L2

template <bool RANDOM_ORDER, bool PREFETCH>
double sweep(const Graph &g, State &s, double tol, int iter, double damping, double &av_max){
    const long N = g.N;
    const long *start = g.start.data();
    const idx_t *neigh = g.neigh.data();
    const double *a = g.a.data();
    const idx_t *seq = s.sequence.data();
    double *av = s.av.data();
    double *field = s.field.data();
    unsigned char *conv = s.conv.data();
    double var = 0, var_i, av_new, sum, h;
    double amax = 0;
    long i;
    for (long p = 0; p < N; p++){
        i = RANDOM_ORDER ? seq[p] : p;
        if (PREFETCH && p + PREFETCH_DIST < N){
            long ip = RANDOM_ORDER ? seq[p + PREFETCH_DIST] : p + PREFETCH_DIST;
            for (long k = start[ip]; k < start[ip + 1]; k++){
                __builtin_prefetch(av + neigh[k], 1, 3);
            }
        }
        sum = 0;
        for (long k = start[i]; k < start[i + 1]; k++){
            sum += a[k] * av[neigh[k]];
        }
        h = 1 - sum;
        if (h > 0){
            av_new = damping * h + (1 - damping) * av[i];
        }else{
            av_new = (1 - damping) * av[i];
        }
        if (std::isnan(av_new) || std::isinf(av_new)){
            cerr << "Error: av_new is nan or inf at site i=" << i << "   iter=" << iter << endl;
            return NAN;
        }
        var_i = fabs(av_new - av[i]);
        if (var_i > var){
            var = var_i;
        }
        conv[i] = var_i < tol;
        field[i] = h;
        av[i] = av_new;
        if (av_new > amax){
            amax = av_new;
        }
    }
    av_max = amax;
    return var;
}


/// same stopping rules as convergence() of IBMF_convergence_T0_seq.h
int convergence(const Graph &g, State &s, double tol, int max_iter, bool &divergence, double damping,
                bool random_order, double maximum = 1e10, int min_consecutive = 5){
    double var, av_max = 0;
    int iter = 0;
    int consecutive = 0;
    s.max_hist.clear();
    bool prefetch = g.N >= PREFETCH_MIN_N;
    while (consecutive < min_consecutive && iter < max_iter){
        if (random_order){
            var = prefetch ? sweep<true, true>(g, s, tol, iter, damping, av_max)
                           : sweep<true, false>(g, s, tol, iter, damping, av_max);
        }else{
            var = prefetch ? sweep<false, true>(g, s, tol, iter, damping, av_max)
                           : sweep<false, false>(g, s, tol, iter, damping, av_max);
        }
        s.max_hist.push_back(av_max);
        iter++;
        if (std::isinf(var) || std::isnan(var) || var > maximum){
            divergence = true;
            return iter;
        }
        if (var < tol){
            consecutive++;
        }else{
            consecutive = 0;
        }
    }
    divergence = false;
    return iter;
}


size_t IBMF_single_try(unsigned long seed_seq, const Graph &g, State &s, double tol, int max_iter,
                       double avn_0, double damping, bool random_init, double dn,
                       unsigned long seed_condinit, bool random_order, bool &divergence, int &iter){
    if (random_order){
        produce_random_seq(seed_seq, g.N, s.sequence);
    }
    init_avgs(s, g.N, avn_0, random_init, dn, seed_condinit);
    auto start = std::chrono::high_resolution_clock::now();
    iter = convergence(g, s, tol, max_iter, divergence, damping, random_order);
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
}


void set_av_prev(State &s){
    s.av_prev = s.av;
}


bool compare_fixed_points(const State &s, long N, double tol_fixed_point){
    double max_diff = 0.0, diff;
    for (long i = 0; i < N; i++){
        diff = fabs(s.av[i] - s.av_prev[i]);
        if (diff > max_diff){
            max_diff = diff;
        }
    }
    cerr << "Max difference in fixed points: " << max_diff << endl;
    return max_diff < tol_fixed_point;
}


void print_results_short(int iter, const State &s, long N, unsigned long seed_graph,
                         unsigned long seed_seq, unsigned long seed_initcond,
                         int max_iter, bool divergence, bool same_fixed_point, size_t elapsed){
    long counter = 0, counter_dead = 0;
    double av = 0, av_sqr = 0, av_max = -INFINITY;
    for (long i = 0; i < N; i++){
        if (!s.conv[i]) counter++;
        if (s.field[i] <= 0) counter_dead++;
        av += s.av[i];
        av_sqr += s.av[i] * s.av[i];
        if (s.av[i] > av_max) av_max = s.av[i];
    }
    av /= N;
    av_sqr /= N;

    if (iter >= max_iter || divergence){
        same_fixed_point = false;
    }
    double max_half = (iter >= 2 && (long) s.max_hist.size() >= iter / 2) ? s.max_hist[iter / 2 - 1] : 0.0;

    cout << iter << "\t";
    if (divergence){
        cout << "diverges";
    }else{
        cout << (iter < max_iter);
    }
    cout << "\t" << av << "\t" << sqrt(fabs(av_sqr - av * av) / N) << "\t" <<
            counter << "\t" << counter_dead << "\t" << seed_graph << "\t" << seed_seq << "\t" <<
            seed_initcond << "\t" << same_fixed_point << "\t" << double(elapsed) / 1000 << "\t" <<
            av_max << "\t" << max_half << endl;
}


void print_avgs_to_file(const Graph &g, const State &s, long N, char *fileavgs){
    ofstream fav(fileavgs);
    double h_i, var_i;
    fav << "#node\tav(n)\tvar(n)" << endl;
    for (long i = 0; i < N; i++){
        h_i = field_in(g, s.av.data(), i);
        var_i = s.av[i] * (h_i - s.av[i]);
        fav << i << "\t" << s.av[i] << "\t" << var_i << endl;
    }
    fav.close();
}


/**
 * @brief Runs over sequences and initial conditions, with the same logic as several_seq_IBMF_T0
 * of IBMF_convergence_T0_seq.h. With print_only_last, the loop stops at the first run that
 * diverges, reaches max_iter or finds a fixed point different from the first one.
 */
void several_seq_IBMF_T0(unsigned long seed_graph, unsigned long seed_seq_init, const Graph &g,
                         State &s, double tol, int max_iter, unsigned long num_seq,
                         double tol_fixed_point, double avn_0, double damping,
                         bool print_only_last, bool print_avgs, char *fileout_base,
                         bool random_init, double dn, unsigned long id_0, int num_init_conds,
                         bool random_order){
    const long N = g.N;
    char fileavgs[400];
    bool divergence = false;
    unsigned long seed_seq, seed_condinit;
    int iter;
    bool same_fixed_point = true;

    auto print_run = [&](unsigned long sq, unsigned long ic, bool same, size_t el){
        print_results_short(iter, s, N, seed_graph, sq, ic, max_iter, divergence, same, el);
        if (print_avgs){
            sprintf(fileavgs, "%s_seedseq_%li_seedinit_%li.txt", fileout_base, sq, ic);
            print_avgs_to_file(g, s, N, fileavgs);
        }
    };

    seed_seq = seed_seq_init;
    seed_condinit = id_0;

    size_t elapsed = IBMF_single_try(seed_seq, g, s, tol, max_iter, avn_0, damping, random_init, dn,
                                     seed_condinit, random_order, divergence, iter);

    if (!print_only_last){
        print_run(seed_seq, seed_condinit, true, elapsed);
    }else if (divergence || iter >= max_iter){
        print_run(seed_seq, seed_condinit, true, elapsed);
    }

    bool make_other_tries = !print_only_last || (!divergence && iter < max_iter);

    if (make_other_tries){
        set_av_prev(s);
        bool cond = true;

        seed_seq = seed_seq_init + 1;
        while (seed_seq < seed_seq_init + num_seq && cond){
            elapsed = IBMF_single_try(seed_seq, g, s, tol, max_iter, avn_0, damping, random_init, dn,
                                      seed_condinit, random_order, divergence, iter);
            same_fixed_point = compare_fixed_points(s, N, tol_fixed_point);
            if (!print_only_last){
                print_run(seed_seq, seed_condinit, same_fixed_point, elapsed);
            }else if (!same_fixed_point || divergence || iter >= max_iter){
                cond = false;
            }
            seed_seq++;
        }

        seed_condinit++;

        while (seed_condinit < id_0 + num_init_conds && cond){
            seed_seq = seed_seq_init;
            while (seed_seq < seed_seq_init + num_seq && cond){
                elapsed = IBMF_single_try(seed_seq, g, s, tol, max_iter, avn_0, damping, random_init, dn,
                                          seed_condinit, random_order, divergence, iter);
                same_fixed_point = compare_fixed_points(s, N, tol_fixed_point);
                if (!print_only_last){
                    print_run(seed_seq, seed_condinit, same_fixed_point, elapsed);
                }else if (!same_fixed_point || divergence || iter >= max_iter){
                    cond = false;
                }
                seed_seq++;
            }
            seed_condinit++;
        }

        if (print_only_last){
            print_run(seed_seq - 1, seed_condinit - 1, same_fixed_point, elapsed);
        }
    }
}

#endif
