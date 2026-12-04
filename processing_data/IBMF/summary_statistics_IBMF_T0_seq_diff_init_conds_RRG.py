__author__ = 'david'

import numpy as np
import os
import fnmatch
import tarfile
import argparse
import time



def filter_files(path, T, lda, eps, N, c, avn0, dn, ninitconds, tol, max_iter, damping, nseq):
    files_mu_sigma = []

    # Define the pattern for matching filenames
    pattern = f'IBMF_seq_RRG_T_{T}_lambda_{lda}_PD_Lotka_Volterra_final_av0_{avn0}_dn_{dn}_ninitconds_{ninitconds}_tol_{tol}_maxiter_{max_iter}_eps_{eps}_mu_*_sigma_*_N_{N}_c_{c}_damping_{damping}_nseq_{nseq}.txt'

    # Iterate through the files in the specified directory
    for filename in os.listdir(path):
        if fnmatch.fnmatch(filename, pattern):
            parts = filename.split('_')
            files_mu_sigma.append((filename, float(parts[24]), float(parts[26])))
    sorted_pairs = sorted(files_mu_sigma, key=lambda x: (x[1], x[2]))  # Sort by mu value
    return sorted_pairs


def summary_statistics(path, filename):
    fin = open(f'{path}/{filename}', 'r')
    all_lines = fin.readlines()
    fin.close()
    return summary_from_lines(all_lines, filename)


def summary_from_lines(all_lines, filename):
    if len(all_lines) > 0:
        av_time = 0.0
        av_num_div = 0.0
        samples_with_deaths = 0
        samples_div_m = 0
        samples_multiple_eq = 0
        av_m = 0.0
        av_m_sqr = 0.0
        runtime_conv = 0.0
        runtime_conv_sqr = 0.0
        numlines = 0
        for line in all_lines:
            line_split = line.split()
            try:
                av_time += int(line_split[0])
                av_num_div += int(line_split[4])
                if line_split[1] != "1":
                    samples_div_m += 1
                else:
                    runtime_conv += float(line_split[10])
                    runtime_conv_sqr += float(line_split[10]) * float(line_split[10])
                if line_split[9] != "1":
                    samples_multiple_eq += 1
                if int(line_split[5]) > 0:
                    samples_with_deaths += 1
                av_m += float(line_split[2])
                av_m_sqr += float(line_split[2]) * float(line_split[2])
                numlines += 1
            except (IndexError, ValueError):
                print(f"Skipping line due to error: {line.strip()}")
        av_time /= numlines
        av_num_div /= numlines
        av_m /= numlines
        av_m_sqr /= numlines
        std_av_m = np.sqrt(abs(av_m_sqr - av_m * av_m))
        if (numlines - samples_div_m) > 0:
            runtime_conv /= (numlines - samples_div_m)
            runtime_conv_sqr /= (numlines - samples_div_m)
            std_runtime_conv = np.sqrt(abs(runtime_conv_sqr - runtime_conv * runtime_conv))
            runtime_conv = f"{runtime_conv:.6f}"
            std_runtime_conv = f"{std_runtime_conv:.6f}"
        else:
            runtime_conv = "nodata"
            std_runtime_conv = "nodata"
        return av_time, av_num_div, samples_div_m, samples_multiple_eq, samples_with_deaths, av_m, std_av_m, \
               runtime_conv, std_runtime_conv, numlines, True
    else:
        print(f"No data found in file {filename}. Returning zeros.")
        return 0.0, 0.0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0, False


def get_all_vals(path, T, lda, eps, N, c, avn0, dn, ninitconds, tol, max_iter, damping, nseq,
                 archive=None, deaths_valid_after=None):
    """
    Summary values for every (mu, sigma). If 'archive' (a .tar.gz with raw files of the same set)
    is given, its members are used for the points they contain and the extracted files in 'path'
    only for the other points. The number of sites with h_i <= 0 (column 5 of the raw files) is
    meaningful only for runs made after commit 9d9e148 (2026-01-20): it is taken from the archive
    and from extracted files modified after 'deaths_valid_after' (epoch seconds); for the other
    points samples_with_deaths is written as -1.
    """
    # sources[(mu, sigma)] = list of (priority, lines, deaths_valid, name); higher priority wins
    sources = {}
    if archive is not None:
        pattern = f'IBMF_seq_RRG_T_{T}_lambda_{lda}_PD_Lotka_Volterra_final_av0_{avn0}_dn_{dn}_ninitconds_{ninitconds}_tol_{tol}_maxiter_{max_iter}_eps_{eps}_mu_*_sigma_*_N_{N}_c_{c}_damping_{damping}_nseq_{nseq}.txt'
        narch = 0
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                name = os.path.basename(member.name)
                if not member.isfile() or not fnmatch.fnmatch(name, pattern):
                    continue
                parts = name.split('_')
                mu, sigma = float(parts[24]), float(parts[26])
                lines = [l.decode() for l in tar.extractfile(member)]
                sources.setdefault((mu, sigma), []).append((float("inf"), lines, True, name))
                narch += 1
        print(f'N={N}: {narch} files read from {os.path.basename(archive)}')
    sorted_data = filter_files(path, T, lda, eps, N, c, avn0, dn, ninitconds, tol, max_iter, damping, nseq)
    for filename, mu, sigma in sorted_data:
        mtime = os.path.getmtime(f'{path}/{filename}')
        with open(f'{path}/{filename}') as fin:
            lines = fin.readlines()
        valid = deaths_valid_after is None or mtime >= deaths_valid_after
        sources.setdefault((mu, sigma), []).append((mtime, lines, valid, filename))

    def graph_seeds(lines):
        seeds = set()
        for l in lines:
            x = l.split()
            if len(x) > 6:
                seeds.add(x[6])
        return seeds

    # Several sources for the same (mu, sigma) (e.g. "mu_-0.000" and "mu_0.000"): sources with
    # disjoint sets of graph seeds are pooled; of two sources with common graph seeds (the same
    # graphs run twice) only the one with higher priority (archive, then most recent) is kept.
    vals = {}
    for key, srcs in sources.items():
        kept = []
        for src in sorted(srcs, key=lambda z: -z[0]):
            seeds = graph_seeds(src[1])
            if all(not (seeds & k_seeds) for _, k_seeds in kept):
                kept.append((src, seeds))
        if len(srcs) > 1:
            print(f'N={N} mu={key[0]} sigma={key[1]}: {len(srcs)} sources, pooled {len(kept)}: ' +
                  ', '.join(k[0][3] for k in kept))
        lines = [l for k in kept for l in k[0][1]]
        res = summary_from_lines(lines, str(key))
        if res[-1]:
            if not all(k[0][2] for k in kept):
                res = res[:4] + (-1,) + res[5:]
            vals[key] = res

    vals_list = []
    for (mu, sigma) in sorted(vals):
        av_time, av_num_div, samples_div_m, samples_multiple_eq, samples_with_deaths, av_m, std_av_m, \
        runtime_conv, std_runtime_conv, nsamples, found = vals[(mu, sigma)]
        vals_list.append((mu, sigma, av_time, av_num_div, samples_div_m, samples_multiple_eq, samples_with_deaths, av_m, std_av_m,
                          runtime_conv, std_runtime_conv, nsamples))
    return vals_list




def print_summary(path_in, path_out, T, lda, eps, N, c, avn0, dn, ninitconds, tol, max_iter, damping, nseq, ndigits,
                  archive=None, deaths_valid_after=None):
    fout = open(f'{path_out}/IBMF_seq_RRG_T_{T}_lambda_{lda}_PD_Lotka_Volterra_summary_av0_{avn0}_dn_{dn}_ninitconds_{ninitconds}_tol_{tol}_maxiter_{max_iter}_eps_{eps}_N_{N}_c_{c}_damping_{damping}_nseq_{nseq}.txt', 'w')
    fout.write("# mu sigma av_time av_div samples_div samples_multiple_eq samples_with_deaths av_m std_m  runtime_conv(s)  std_runtime_conv(s)  nsamples\n")
    vals_list = get_all_vals(path_in, T, lda, eps, N, c, avn0, dn, ninitconds, tol, max_iter, damping, nseq,
                             archive, deaths_valid_after)
    for vals in vals_list:
        mu, sigma, av_time, av_num_div, samples_div_m, samples_multiple_eq, samples_with_deaths, av_m, std_av_m, \
        runtime_conv, std_runtime_conv, nsamples = vals
        fout.write(f"{mu:.{ndigits}f} {sigma:.{ndigits}f} {av_time:.6f} {av_num_div:.6f} {samples_div_m} {samples_multiple_eq} {samples_with_deaths} {av_m:.6f} {std_av_m:.6f} {runtime_conv} {std_runtime_conv} {nsamples}\n")
    fout.close()


def main():
    T = "0.000"
    lda = "0.000"
    eps = "0.000"
    avn0 = "0.5"
    dn = "0.5"
    ninitconds = "10"
    tol = "1e-6"
    max_iter = "10000"
    # N_list = ["128", "256", "512", "1024", "2048", "4096", "8192", "16384", "32768", "65536", "131072", "262144", "524288", "1048576", "2097152", "4194304"]
    N_list = ["32768", "65536", "131072", "262144", "524288", "1048576", "2097152", "4194304", "8388608"]
    c = "3"
    damping = "0.2"
    nseq = "1"

    # path_in = "/media/david/Data/UH/Grupo_de_investigacion/Ecology/Results/IBMF/AllData/PhaseDiagram/T0/"
    # path_out = "/media/david/Data/UH/Grupo_de_investigacion/Ecology/Results/IBMF/"
    path_in = "/media/david/Seagate Expansion Drive/Salva/Salva_Data_Investigacion/Grupo_de_investigacion/Ecology/Results/IBMF/AllData/PhaseDiagram/T0/"
    path_out = "/media/david/Seagate Expansion Drive/Salva/Salva_Data_Investigacion/Grupo_de_investigacion/Ecology/Results/IBMF/"
    # path_in = "/mnt/d/Research/Ecology/Results/IBMF/AllData/PhaseDiagram/T0/"
    # path_out = "/mnt/d/Research/Ecology/Results/IBMF/"

    
    
    ndigits = 3

    parser = argparse.ArgumentParser(description="Summaries of the T=0 IBMF runs with several initial conditions.")
    parser.add_argument("--path-in", default=path_in)
    parser.add_argument("--path-out", default=path_out)
    parser.add_argument("--N", nargs="+", default=N_list)
    parser.add_argument("--archive", default=None, help=".tar.gz with raw files that take priority over --path-in")
    parser.add_argument("--deaths-valid-after", default=None,
                        help="date YYYY-MM-DD; deaths of extracted files modified before it are written as -1")
    args = parser.parse_args()
    dva = None
    if args.deaths_valid_after is not None:
        dva = time.mktime(time.strptime(args.deaths_valid_after, "%Y-%m-%d"))

    for N in args.N:
        print_summary(args.path_in, args.path_out, T, lda, eps, N, c, avn0, dn, ninitconds, tol, max_iter, damping, nseq, ndigits,
                      args.archive, dva)
    return 0


if __name__ == '__main__':
    main()
