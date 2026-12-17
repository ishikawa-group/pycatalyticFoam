// OpenSMOKE++（catalyticFoam 同梱版）で熱力学・輸送・気相/表面反応速度を計算し、
// pyopensmoke の検証用参照値を JSON 風テキストで出力する小さなドライバ。
// 使い方: ref_driver <出力 JSON> <kinetics folder> <T K> <P Pa> <x_1..x_NC> [z_1..z_NS] [Gamma]
// OpenSMOKE++ のログは標準出力へ出るため、JSON はファイルへ書く。
#include "OpenSMOKEpp"
#include "maps/Maps_CHEMKIN"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <boost/filesystem.hpp>
using namespace OpenSMOKE;

static std::ostringstream out;

static void print_vec(const char* name, const double* v, int n)
{
	out << "\"" << name << "\": [";
	for (int i = 0; i < n; i++) out << std::setprecision(17) << v[i] << (i + 1 < n ? ", " : "");
	out << "],\n";
}

int main(int argc, char** argv)
{
	const std::string out_file = argv[1];
	boost::filesystem::path folder = argv[2];
	const double T = atof(argv[3]);
	const double P = atof(argv[4]);

	boost::property_tree::ptree ptree;
	boost::property_tree::read_xml((folder / "kinetics.xml").string(), ptree);
	ThermodynamicsMap_CHEMKIN thermo(ptree);
	TransportPropertiesMap_CHEMKIN transport(ptree);
	KineticsMap_CHEMKIN kinetics(thermo, ptree);
	const int NC = thermo.NumberOfSpecies();

	int k = 5;
	std::vector<double> x(NC);
	for (int i = 0; i < NC; i++) x[i] = atof(argv[k++]);

	thermo.SetTemperature(T); thermo.SetPressure(P);
	transport.SetTemperature(T); transport.SetPressure(P);
	kinetics.SetTemperature(T); kinetics.SetPressure(P);

	out << "{\n";
	std::vector<double> cp(NC), h(NC), s(NC);
	thermo.cpMolar_Species(cp.data()); thermo.hMolar_Species(h.data()); thermo.sMolar_Species(s.data());
	print_vec("cp_molar_species", cp.data(), NC);
	print_vec("h_molar_species", h.data(), NC);
	print_vec("s_molar_species", s.data(), NC);
	double cpmix = thermo.cpMolar_Mixture_From_MoleFractions(x.data());
	double hmix = thermo.hMolar_Mixture_From_MoleFractions(x.data());
	out << "\"cp_molar_mix\": " << std::setprecision(17) << cpmix << ",\n";
	out << "\"h_molar_mix\": " << std::setprecision(17) << hmix << ",\n";
	double mu = transport.DynamicViscosity(x.data());
	double lambda = transport.ThermalConductivity(x.data());
	std::vector<double> D(NC), teta(NC);
	transport.MassDiffusionCoefficients(D.data(), x.data());
	transport.ThermalDiffusionRatios(teta.data(), x.data());
	out << "\"viscosity\": " << std::setprecision(17) << mu << ",\n";
	out << "\"conductivity\": " << std::setprecision(17) << lambda << ",\n";
	print_vec("mixture_diffusion", D.data(), NC);
	print_vec("thermal_diffusion_ratios", teta.data(), NC);

	const double cTot = P / (PhysicalConstants::R_J_kmol * T);
	std::vector<double> c(NC), R(NC);
	for (int i = 0; i < NC; i++) c[i] = cTot * x[i];
	kinetics.ReactionRates(c.data());
	kinetics.FormationRates(R.data());
	print_vec("gas_production_rates", R.data(), NC);
	out << "\"gas_heat_release\": " << std::setprecision(17) << kinetics.HeatRelease(R.data()) << ",\n";

	if (boost::filesystem::exists(folder / "kinetics.surface.xml"))
	{
		boost::property_tree::ptree ptree_s;
		boost::property_tree::read_xml((folder / "kinetics.surface.xml").string(), ptree_s);
		ThermodynamicsMap_Surface_CHEMKIN thermo_s(ptree_s);
		KineticsMap_Surface_CHEMKIN kinetics_s(thermo_s, ptree_s);
		const int NS = thermo_s.number_of_site_species();
		const int NP = thermo_s.number_of_site_phases(0);
		std::vector<double> z(NS), Gamma(NP), a(1, 0.);
		for (int i = 0; i < NS; i++) z[i] = atof(argv[k++]);
		for (int i = 0; i < NP; i++) Gamma[i] = (k < argc) ? atof(argv[k++]) : thermo_s.matrix_densities_site_phases()[0][i];
		thermo_s.SetTemperature(T); thermo_s.SetPressure(P);
		kinetics_s.SetTemperature(T); kinetics_s.SetPressure(P);
		kinetics_s.ReactionEnthalpiesAndEntropies();
		kinetics_s.KineticConstants();
		kinetics_s.ReactionRates(c.data(), z.data(), a.data(), Gamma.data());
		std::vector<double> Rg(NC), Rs(NS), Rb(1), Rp(NP);
		kinetics_s.FormationRates(Rg.data(), Rs.data(), Rb.data(), Rp.data());
		print_vec("surface_net_reaction_rates", kinetics_s.GiveMeReactionRates().data(), kinetics_s.NumberOfReactions());
		print_vec("surface_gas_production_rates", Rg.data(), NC);
		print_vec("surface_site_production_rates", Rs.data(), NS);
		print_vec("surface_phase_production_rates", Rp.data(), NP);
		out << "\"surface_heat_release\": " << std::setprecision(17) << kinetics_s.HeatRelease(Rg.data(), Rs.data(), Rb.data()) << ",\n";
	}
	out << "\"T\": " << T << ", \"P\": " << P << "\n}\n";
	std::ofstream f(out_file.c_str());
	f << out.str();
	return 0;
}
