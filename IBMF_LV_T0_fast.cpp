#include "IBMF_T0_fast.h"

/**
 * @file IBMF_LV_T0_fast.cpp
 * @brief Zero-temperature IBMF for Lotka-Volterra dynamics, graph in contiguous arrays.
 *
 * Same command line as IBMF_LV_sequential.cpp (T must be 0; --print_distr is not available),
 * plus
 *   --order index|random   update order of the species (default: index).
 * With --order random the runs reproduce those of IBMF_LV_sequential.cpp at T=0 one by one.
 * See IBMF_T0_fast.h for the output columns (column 12 is the maximum abundance).
 *
 * Compile:  g++ -O2 IBMF_LV_T0_fast.cpp -o IBMF_LV_T0_fast.out -lgsl -lgslcblas -lm
 */

using namespace std;


void print_help(char *name){
    cerr << "Usage: " << name << endl;
    cerr << "--avn_0  [double: 0.08]  ::  initial average abundance" << endl;
    cerr << "--random_init  dn  id_0  num_init_conds  ::  abundances uniform in [avn_0-dn, avn_0+dn] (cut at 0), for the seeds id_0 ... id_0+num_init_conds-1" << endl;
    cerr << "-T or --temp  [double: 0]  ::  temperature (only 0 is accepted)" << endl;
    cerr << "--lambda  [double]  ::  accepted and ignored (T=0)" << endl;
    cerr << "--tol  [double: 1e-6]  ::  tolerance for the convergence of the abundances" << endl;
    cerr << "--max_iter  [int: 10000]  ::  maximum number of sweeps" << endl;
    cerr << "--seed_seq  [unsigned long: 1]  ::  first seed of the update sequence (only --order random)" << endl;
    cerr << "--num_seq  [int: 1]  ::  number of sequences (with --order index all of them are the index order)" << endl;
    cerr << "--tol_fp  [double: 1e-2]  ::  maximum difference between abundances of equal fixed points" << endl;
    cerr << "--damping  [double: 1.0]  ::  damping (1 means no damping)" << endl;
    cerr << "--order  [index|random: index]  ::  update order of the species" << endl;
    cerr << "--print_avgs  ::  print the individual abundances" << endl;
    cerr << "--print_only_last  ::  stop at the first run that diverges, reaches max_iter or finds another fixed point, and print only that run (or the last one)" << endl;
    cerr << "--gr_inside  ::  generate the graph (otherwise read it from standard input)" << endl;
    cerr << "--eps  [double: 1.0]  ::  probability that a_ji = a_ij" << endl;
    cerr << "--mu  [double: 0.2]  ::  mean of the couplings" << endl;
    cerr << "--sigma  [double: 0.0]  ::  standard deviation of the couplings" << endl;
    cerr << "--seed_graph  [unsigned long: 1]  ::  seed of the graph" << endl;
    cerr << "-N or --size  [long: 1024]  ::  number of species" << endl;
    cerr << "-c or --connect  [3]  ::  degree (RRG) or mean degree (ER)" << endl;
    cerr << "--graph_type  [RRG|ER: RRG]" << endl;
    cerr << "--input_graph_name  [string]  ::  name used in the output files when the graph is read from standard input" << endl;
    cerr << "--alpha_inverse  ::  read the couplings of the input graph in the inverse order" << endl;
    cerr << "--print_params  ::  print the parameters" << endl;
}


int main(int argc, char *argv[]) {
    double avn_0 = 0.08;
    bool random_init = false;
    double dn = 0;
    unsigned long id_0 = 1;
    int num_init_conds = 1;
    double T = 0.0;
    double tol = 1e-6;
    int max_iter = 10000;
    unsigned long seed_seq = 1;
    unsigned long num_seq = 1;
    double tol_fixed_point = 1e-2;
    double damping = 1.0;
    bool random_order = false;
    bool print_avgs = false;
    bool print_only_last = false;
    bool gr_inside = false;
    bool print_params = false;
    bool alpha_inverse = false;
    double eps = 1.0;
    double mu = 0.2;
    double sigma = 0.0;
    long N = 1024;
    double c_arg = 3.0;
    unsigned long seed_graph = 1;
    string graph_type = "RRG";
    char gr_str[200];
    sprintf(gr_str, "input_graph");

    int k = 1;
    auto need = [&](int n){
        if (k + n >= argc){
            cerr << "Missing value for " << argv[k] << endl;
            exit(1);
        }
    };
    while (k < argc){
        string arg = argv[k];
        if (arg == "-h" || arg == "--help"){ print_help(argv[0]); return 0; }
        else if (arg == "--avn_0"){ need(1); avn_0 = atof(argv[k + 1]); k += 2; }
        else if (arg == "--random_init"){ need(3); random_init = true; dn = atof(argv[k + 1]);
                                          id_0 = atol(argv[k + 2]); num_init_conds = atoi(argv[k + 3]); k += 4; }
        else if (arg == "-T" || arg == "--temp"){ need(1); T = atof(argv[k + 1]); k += 2; }
        else if (arg == "--lambda"){ need(1); k += 2; }
        else if (arg == "--tol"){ need(1); tol = atof(argv[k + 1]); k += 2; }
        else if (arg == "--max_iter"){ need(1); max_iter = atoi(argv[k + 1]); k += 2; }
        else if (arg == "--seed_seq"){ need(1); seed_seq = atol(argv[k + 1]); k += 2; }
        else if (arg == "--num_seq"){ need(1); num_seq = atol(argv[k + 1]); k += 2; }
        else if (arg == "--tol_fp"){ need(1); tol_fixed_point = atof(argv[k + 1]); k += 2; }
        else if (arg == "--damping"){ need(1); damping = atof(argv[k + 1]); k += 2; }
        else if (arg == "--order"){ need(1); string o = argv[k + 1];
            if (o == "index") random_order = false;
            else if (o == "random") random_order = true;
            else { cerr << "--order must be index or random" << endl; exit(1); }
            k += 2; }
        else if (arg == "--print_avgs"){ print_avgs = true; k++; }
        else if (arg == "--print_only_last"){ print_only_last = true; k++; }
        else if (arg == "--gr_inside"){ gr_inside = true; k++; }
        else if (arg == "--eps"){ need(1); eps = atof(argv[k + 1]); k += 2; }
        else if (arg == "--mu"){ need(1); mu = atof(argv[k + 1]); k += 2; }
        else if (arg == "--sigma"){ need(1); sigma = atof(argv[k + 1]); k += 2; }
        else if (arg == "--seed_graph"){ need(1); seed_graph = atol(argv[k + 1]); k += 2; }
        else if (arg == "-N" || arg == "--size"){ need(1); N = atol(argv[k + 1]); k += 2; }
        else if (arg == "-c" || arg == "--connect"){ need(1); c_arg = atof(argv[k + 1]); k += 2; }
        else if (arg == "--graph_type"){ need(1); graph_type = argv[k + 1];
            if (graph_type != "RRG" && graph_type != "ER"){ cerr << "graph_type must be RRG or ER" << endl; exit(1); }
            k += 2; }
        else if (arg == "--input_graph_name"){ need(1); snprintf(gr_str, sizeof(gr_str), "%s", argv[k + 1]); k += 2; }
        else if (arg == "--alpha_inverse"){ alpha_inverse = true; k++; }
        else if (arg == "--print_params"){ print_params = true; k++; }
        else if (arg == "--print_distr"){ cerr << "--print_distr is not available at T=0" << endl; exit(1); }
        else { cerr << "Unknown argument: " << arg << endl; exit(1); }
    }

    if (T != 0){
        cerr << "This program works only at T=0; use IBMF_LV_sequential for T>0" << endl;
        exit(1);
    }

    cout << fixed;

    Graph g;
    auto t0 = std::chrono::steady_clock::now();
    if (gr_inside){
        gsl_rng *r;
        init_ran(r, seed_graph);
        if (graph_type == "RRG"){
            int c = (int) round(c_arg);
            init_graph_inside_RRG(g, N, c, eps, mu, sigma, r);
            sprintf(gr_str, "gr_inside_RRG_eps_%.3lf_mu_%.3lf_sigma_%.3lf_N_%li_c_%d_seedgraph_%li", eps, mu, sigma, N, c, seed_graph);
        }else{
            init_graph_inside_RGER_full_asym(g, N, c_arg, mu, sigma, r);
            sprintf(gr_str, "gr_inside_RRG_eps_%.3lf_mu_%.3lf_sigma_%.3lf_N_%li_c_%.3lf_seedgraph_%li", eps, mu, sigma, N, c_arg, seed_graph);
        }
        gsl_rng_free(r);
    }else{
        init_graph_from_input(g, N, alpha_inverse);
    }
    double t_graph = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    if (print_params){
        cerr << "avn_0=" << avn_0 << "  random_init=" << random_init << "  dn=" << dn << "  id_0=" << id_0
             << "  num_init_conds=" << num_init_conds << "  tol=" << tol << "  max_iter=" << max_iter
             << "  seed_seq=" << seed_seq << "  num_seq=" << num_seq << "  tol_fp=" << tol_fixed_point
             << "  damping=" << damping << "  order=" << (random_order ? "random" : "index")
             << "  print_only_last=" << print_only_last << "  graph: " << gr_str << endl;
    }
    cerr << "Graph built in " << t_graph << " s" << endl;

    State s;
    s.resize(N);

    char fileout_base[400];
    sprintf(fileout_base, "IBMF_T0_%s_%s_Lotka_Volterra_final_av0_%.3lf_dn_%.3lf_tol_%.1e_maxiter_%d_damping_%.2lf",
            random_order ? "seq" : "idx", gr_str, avn_0, dn, tol, max_iter, damping);

    several_seq_IBMF_T0(seed_graph, seed_seq, g, s, tol, max_iter, num_seq, tol_fixed_point,
                        avn_0, damping, print_only_last, print_avgs, fileout_base,
                        random_init, dn, id_0, num_init_conds, random_order);

    return 0;
}
