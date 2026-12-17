// catalyticFoam の BatchReactor*（solver/ode）と OpenSMOKE++ の Gear 法（MultiValueSolver）で
// 1 セル分の反応ステップを積分し、pyopensmoke.reactors の検証用参照値を出力するドライバ。
// chemistryHeterogeneous_DI.H / chemistryHomogeneous_DI.H と同じ初期値・許容誤差・上下限を使う。
//
// 使い方:
//   ref_reactor <出力 JSON> <kinetics folder> het <constP 0/1> <energy 0/1> <homogeneous 0/1> <reactionHeat 0/1>
//               <alfa> <rtol> <atol> <T K> <P Pa> <mass kg> <volume m3> <area m2> <n_times> <t_1..t_n> <Y_1..Y_NC> <z_1..z_NS>
//   ref_reactor <出力 JSON> <kinetics folder> hom <constP 0/1> <energy 0/1> <rtol> <atol> <T K> <P Pa> <rho kg/m3>
//               <n_times> <t_1..t_n> <Y_1..Y_NC>
// 出力は各時刻の解（正規化前）。
#include "OpenSMOKEpp"
#include "maps/Maps_CHEMKIN"
#include "math/native-ode-solvers/MultiValueSolver"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <chrono>
#include <cstdlib>
#include <boost/filesystem.hpp>

#include "BatchReactorHomogeneousConstantPressure.H"
#include "BatchReactorHomogeneousConstantPressure_ODE_Interface.H"
#include "BatchReactorHomogeneousConstantVolume.H"
#include "BatchReactorHomogeneousConstantVolume_ODE_Interface.H"
#include "BatchReactorHeterogeneousConstantPressure.H"
#include "BatchReactorHeterogeneousConstantPressure_ODE_Interface.H"
#include "BatchReactorHeterogeneousConstantVolume.H"
#include "BatchReactorHeterogeneousConstantVolume_ODE_Interface.H"

using namespace OpenSMOKE;

static std::ostringstream out;
static double seconds_per_run = 0.;

static void print_solution(const std::vector<Eigen::VectorXd>& sol)
{
	out << "\"y\": [\n";
	for (size_t j = 0; j < sol.size(); j++)
	{
		out << "[";
		for (int i = 0; i < sol[j].size(); i++) out << std::setprecision(17) << sol[j](i) << (i + 1 < sol[j].size() ? ", " : "");
		out << "]" << (j + 1 < sol.size() ? ",\n" : "\n");
	}
	out << "]\n";
}

template <typename Solver>
static void configure(Solver& solver, double rtol, double atol, const Eigen::VectorXd& yMin, const Eigen::VectorXd& yMax)
{
	solver.SetAbsoluteTolerances(atol);
	solver.SetRelativeTolerances(rtol);
	solver.SetMinimumValues(yMin);
	solver.SetMaximumValues(yMax);
}

int main(int argc, char** argv)
{
	const std::string out_file = argv[1];
	boost::filesystem::path folder = argv[2];
	const std::string mode = argv[3];

	boost::property_tree::ptree ptree;
	boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
	ThermodynamicsMap_CHEMKIN thermo(ptree);
	KineticsMap_CHEMKIN kinetics(thermo, ptree);
	const unsigned int NC = thermo.NumberOfSpecies();
	std::vector<Eigen::VectorXd> solutions;
	int k = 4;

	if (mode == "het")
	{
		boost::property_tree::ptree ptree_s;
		boost::property_tree::read_xml((folder / "kinetics.surface.xml").string(), ptree_s);
		ThermodynamicsMap_Surface_CHEMKIN thermo_s(ptree_s);
		KineticsMap_Surface_CHEMKIN kinetics_s(thermo_s, ptree_s);
		const unsigned int SURF_NC = thermo_s.number_of_site_species();
		const unsigned int SURF_NP = thermo_s.number_of_site_phases(0);
		const unsigned int NEQ = NC + 1 + SURF_NP + SURF_NC + 1;

		const bool constP = atoi(argv[k++]) != 0;
		const bool energy = atoi(argv[k++]) != 0;
		const bool homogeneous = atoi(argv[k++]) != 0;
		const bool reactionHeat = atoi(argv[k++]) != 0;
		const double alfa = atof(argv[k++]);
		const double rtol = atof(argv[k++]);
		const double atol = atof(argv[k++]);
		const double T = atof(argv[k++]);
		const double P = atof(argv[k++]);
		const double mass = atof(argv[k++]);
		const double volume = atof(argv[k++]);
		const double area = atof(argv[k++]);
		const int n_times = atoi(argv[k++]);
		std::vector<double> times(n_times);
		for (int j = 0; j < n_times; j++) times[j] = atof(argv[k++]);

		Eigen::VectorXd yMin(NEQ); for (unsigned int i = 0; i < NEQ; i++) yMin(i) = 0.; yMin(NEQ - 1) = 200.;
		Eigen::VectorXd yMax(NEQ); for (unsigned int i = 0; i < NEQ; i++) yMax(i) = 1.; yMax(NEQ - 1) = 5000.;
		Eigen::VectorXd y0(NEQ), yf(NEQ);
		for (unsigned int i = 0; i < NC; i++) y0(i) = atof(argv[k++]);
		y0(NC) = mass;
		for (unsigned int i = 0; i < SURF_NP; i++) y0(NC + 1 + i) = thermo_s.matrix_densities_site_phases()[0][i];
		for (unsigned int i = 0; i < SURF_NC; i++) y0(NC + 1 + SURF_NP + i) = atof(argv[k++]);
		y0(NEQ - 1) = T;

		if (constP)
		{
			BatchReactorHeterogeneousConstantPressure reactor(thermo, kinetics, thermo_s, kinetics_s);
			typedef OdeSMOKE::KernelDense<BatchReactorHeterogeneousConstantPressure_ODE_OpenSMOKE> Kernel;
			typedef OdeSMOKE::MethodGear<Kernel> Method;
			OdeSMOKE::MultiValueSolver<Method> solver;
			solver.SetReactor(&reactor);
			reactor.SetReactor(P, area, alfa);
			reactor.SetEnergyEquation(energy);
			reactor.SetReactionHeatFromHeterogeneousReactions(reactionHeat);
			reactor.SetHomogeneousReactions(homogeneous);
			// 環境変数 PYOS_REPEAT を与えると、同じ積分を繰り返して 1 回あたりの時間を測る（性能比較用）
			const int repeat = getenv("PYOS_REPEAT") ? atoi(getenv("PYOS_REPEAT")) : 1;
			const auto start = std::chrono::steady_clock::now();
			for (int rep = 0; rep < repeat; rep++)
			{
				solutions.clear();
				solver.SetInitialConditions(0., y0);
				configure(solver, rtol, atol, yMin, yMax);
				for (int j = 0; j < n_times; j++) { solver.Solve(times[j]); solver.Solution(yf); solutions.push_back(yf); }
			}
			seconds_per_run = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / repeat;
		}
		else
		{
			BatchReactorHeterogeneousConstantVolume reactor(thermo, kinetics, thermo_s, kinetics_s);
			typedef OdeSMOKE::KernelDense<BatchReactorHeterogeneousConstantVolume_ODE_OpenSMOKE> Kernel;
			typedef OdeSMOKE::MethodGear<Kernel> Method;
			OdeSMOKE::MultiValueSolver<Method> solver;
			solver.SetReactor(&reactor);
			reactor.SetReactor(volume, area, alfa);
			reactor.SetEnergyEquation(energy);
			reactor.SetReactionHeatFromHeterogeneousReactions(reactionHeat);
			reactor.SetHomogeneousReactions(homogeneous);
			solver.SetInitialConditions(0., y0);
			configure(solver, rtol, atol, yMin, yMax);
			for (int j = 0; j < n_times; j++) { solver.Solve(times[j]); solver.Solution(yf); solutions.push_back(yf); }
		}
	}
	else
	{
		const unsigned int NEQ = NC + 1;
		const bool constP = atoi(argv[k++]) != 0;
		const bool energy = atoi(argv[k++]) != 0;
		const double rtol = atof(argv[k++]);
		const double atol = atof(argv[k++]);
		const double T = atof(argv[k++]);
		const double P = atof(argv[k++]);
		const double rho = atof(argv[k++]);
		const int n_times = atoi(argv[k++]);
		std::vector<double> times(n_times);
		for (int j = 0; j < n_times; j++) times[j] = atof(argv[k++]);
		Eigen::VectorXd yMin(NEQ); for (unsigned int i = 0; i < NEQ; i++) yMin(i) = 0.; yMin(NC) = 200.;
		Eigen::VectorXd yMax(NEQ); for (unsigned int i = 0; i < NEQ; i++) yMax(i) = 1.; yMax(NC) = 6000.;
		Eigen::VectorXd y0(NEQ), yf(NEQ);
		for (unsigned int i = 0; i < NC; i++) y0(i) = atof(argv[k++]);
		y0(NC) = T;
		if (constP)
		{
			BatchReactorHomogeneousConstantPressure reactor(thermo, kinetics);
			typedef OdeSMOKE::KernelDense<BatchReactorHomogeneousConstantPressure_ODE_OpenSMOKE> Kernel;
			typedef OdeSMOKE::MethodGear<Kernel> Method;
			OdeSMOKE::MultiValueSolver<Method> solver;
			solver.SetReactor(&reactor);
			reactor.SetReactor(P);
			reactor.SetEnergyEquation(energy);
			solver.SetInitialConditions(0., y0);
			configure(solver, rtol, atol, yMin, yMax);
			for (int j = 0; j < n_times; j++) { solver.Solve(times[j]); solver.Solution(yf); solutions.push_back(yf); }
		}
		else
		{
			BatchReactorHomogeneousConstantVolume reactor(thermo, kinetics);
			typedef OdeSMOKE::KernelDense<BatchReactorHomogeneousConstantVolume_ODE_OpenSMOKE> Kernel;
			typedef OdeSMOKE::MethodGear<Kernel> Method;
			OdeSMOKE::MultiValueSolver<Method> solver;
			solver.SetReactor(&reactor);
			reactor.SetReactor(1.0, P, rho);
			reactor.SetEnergyEquation(energy);
			solver.SetInitialConditions(0., y0);
			configure(solver, rtol, atol, yMin, yMax);
			for (int j = 0; j < n_times; j++) { solver.Solve(times[j]); solver.Solution(yf); solutions.push_back(yf); }
		}
	}

	out << "{\n";
	out << "\"seconds_per_run\": " << std::setprecision(6) << seconds_per_run << ",\n";
	print_solution(solutions);
	out << "}\n";
	std::ofstream f(out_file.c_str());
	f << out.str();
	return 0;
}
