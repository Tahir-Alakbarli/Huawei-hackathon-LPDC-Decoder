#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#ifndef MODEL
#define MODEL 1
#endif
#ifndef SOFT_BETA
#define SOFT_BETA 1.0f
#endif
#ifndef SOFT_BETA_END
#define SOFT_BETA_END 1.0f
#endif
#ifndef HARD_MIX
#define HARD_MIX 0.0f
#endif
#ifndef HARD_MIX_END
#define HARD_MIX_END 0.0f
#endif
#ifndef STEP_SCALE
#define STEP_SCALE 1.0f
#endif
#ifndef FORCE_SCALE
#define FORCE_SCALE 1.0f
#endif
#ifndef PENALTY_SCALE
#define PENALTY_SCALE 1.0f
#endif
#ifndef FRICTION
#define FRICTION 6.0f
#endif
#ifndef PATH_CHOICE
#define PATH_CHOICE 1
#endif
#ifndef SELECTION_STYLE
#define SELECTION_STYLE 0
#endif
#ifndef REDUCED_SOFT
#define REDUCED_SOFT 1
#endif
#ifndef REDUCED_MOMENTUM
#define REDUCED_MOMENTUM 1
#endif
#ifndef REDUCED_PENALTY
#define REDUCED_PENALTY 4.0f
#endif
#ifndef REDUCED_PATH
#define REDUCED_PATH 0
#endif

class Input {
    static constexpr int size = 1 << 16;
    char buffer[size];
    int pos = 0, end = 0;
public:
    int get() {
        if (pos >= end) {
            end = static_cast<int>(fread(buffer, 1, size, stdin));
            pos = 0;
            if (end == 0) return -1;
        }
        return static_cast<unsigned char>(buffer[pos++]);
    }
    int next() {
        int c = get();
        while (c >= 0 && c <= ' ') c = get();
        return c;
    }
    int integer() {
        int c = next(), result = 0;
        if (c < 0) return -1;
        bool neg = c == '-';
        if (neg) c = get();
        while (c >= '0' && c <= '9') {
            result = result * 10 + c - '0';
            c = get();
        }
        return neg ? -result : result;
    }
    float real() {
        int c = next();
        char word[128];
        int n = 0;
        while (c > ' ' && c >= 0) {
            if (n >= 127) std::exit(2);
            word[n++] = static_cast<char>(c);
            c = get();
        }
        word[n] = '\0';
        return std::strtof(word, nullptr);
    }
};

constexpr int steps = 50;
constexpr int restarts = 6;
struct Parameters {
    float init_gain;
    const float *gains, *info_weights, *dt, *pump, *xi, *penalty;
    float selection_weight;
    bool reduced, path_selection;
};

const float low_gains[6] = {0.25f,0.5f,1.0f,1.5f,2.0f,4.0f};
const float low_info_weights[6] = {1.0f,1.0f,1.0f,1.0f,1.0f,1.0f};
const float low_dt[50] = {0.255810082f,0.247592002f,0.246461362f,0.241963878f,0.243374497f,0.239831463f,0.242374375f,0.239023119f,0.235715255f,0.233989134f,0.231379285f,0.22753571f,0.224792719f,0.222565889f,0.218539208f,0.21916759f,0.217976958f,0.215426371f,0.213060588f,0.212703899f,0.209912345f,0.211856499f,0.210150972f,0.209596485f,0.211230263f,0.208843529f,0.208485961f,0.210212812f,0.210403472f,0.207069308f,0.209349006f,0.208135396f,0.208074287f,0.205970526f,0.206361294f,0.204944789f,0.204391658f,0.203733906f,0.202753216f,0.202561766f,0.20038645f,0.200948507f,0.198166549f,0.198550716f,0.197701514f,0.197154909f,0.197195649f,0.19664146f,0.196086854f,0.197585657f};
const float low_p[50] = {0.0212939419f,0.0406444371f,0.0589634813f,0.077120468f,0.0933248401f,0.108114064f,0.121815354f,0.136528641f,0.151438192f,0.167453229f,0.182486266f,0.200000435f,0.215898514f,0.232600674f,0.249220341f,0.266586721f,0.281662047f,0.297038764f,0.315021455f,0.331518084f,0.350675851f,0.364256978f,0.381428599f,0.398330271f,0.416859448f,0.431317866f,0.457143068f,0.471193969f,0.479968965f,0.512282729f,0.522734582f,0.541819513f,0.564718544f,0.584592402f,0.604928851f,0.625974059f,0.641510725f,0.661165237f,0.672720313f,0.690790832f,0.706780434f,0.733479023f,0.764114976f,0.788017869f,0.810122728f,0.832082272f,0.855709195f,0.874339938f,0.896876156f,0.88729322f};
const float low_xi[50] = {2.02765727f,1.98499668f,1.97148597f,1.95416343f,1.95446801f,1.94040775f,1.9383328f,1.92536056f,1.91396546f,1.90838373f,1.88679028f,1.87658644f,1.86000669f,1.84908235f,1.82680774f,1.82171583f,1.81073236f,1.79970956f,1.79066908f,1.78597319f,1.76796365f,1.78049123f,1.76786911f,1.76240456f,1.77788198f,1.7627722f,1.75967085f,1.77231765f,1.76842034f,1.75407839f,1.7664367f,1.75425792f,1.76021194f,1.74723792f,1.74864984f,1.74138057f,1.73497689f,1.73304021f,1.7220552f,1.72434974f,1.70528567f,1.71490133f,1.6993891f,1.70181453f,1.69681728f,1.69419837f,1.69488394f,1.69161248f,1.68820584f,1.69703877f};
const float low_lam[50] = {0.15901649f,0.294002742f,0.431686014f,0.559867024f,0.69994545f,0.825472116f,0.975768328f,1.09570992f,1.21609414f,1.34186447f,1.46974277f,1.57424641f,1.7030983f,1.81158328f,1.95339751f,2.08090091f,2.21527719f,2.35173631f,2.47697663f,2.61967444f,2.71389103f,2.89664578f,3.01613879f,3.14276958f,3.31223631f,3.42087913f,3.54052925f,3.72811365f,3.88326144f,3.96205235f,4.15121746f,4.27629471f,4.41949415f,4.52408791f,4.67290306f,4.7991538f,4.93858862f,5.07345819f,5.21821356f,5.3582902f,5.50482368f,5.58735323f,5.74469805f,5.88363361f,6.0174942f,6.1545248f,6.29038858f,6.43599367f,6.5787468f,6.85166121f};
const float mid_gains[6] = {2.0f,1.0f,0.5f,0.5f,2.0f,2.0f};
const float mid_info_weights[6] = {2.0f,1.0f,2.0f,1.0f,0.5f,1.0f};
const float mid_dt[50] = {0.313186496f,0.31311366f,0.313568652f,0.309356809f,0.310373008f,0.305346221f,0.306261569f,0.299861938f,0.292755932f,0.286416948f,0.278603017f,0.268929601f,0.260493279f,0.252443463f,0.242740959f,0.238411695f,0.23303318f,0.22644645f,0.221072823f,0.218095839f,0.213532731f,0.213505909f,0.210706189f,0.209114417f,0.209966257f,0.206835628f,0.205999538f,0.206948623f,0.206679791f,0.20285061f,0.204721704f,0.203037739f,0.202698231f,0.200188264f,0.20035471f,0.198570907f,0.197833404f,0.196801782f,0.19566603f,0.195111901f,0.192845672f,0.193056256f,0.190229759f,0.190293446f,0.189351648f,0.188529909f,0.188478291f,0.18765673f,0.187039673f,0.188167185f};
const float mid_p[50] = {0.0271326974f,0.0564448014f,0.0807577446f,0.0983848348f,0.106778011f,0.113239765f,0.121955648f,0.133442342f,0.146051154f,0.160376936f,0.173779652f,0.189946651f,0.204615042f,0.22029236f,0.23585698f,0.252335668f,0.266572207f,0.281240135f,0.298369527f,0.314227283f,0.332542837f,0.345650285f,0.361994267f,0.37830472f,0.396104991f,0.410155773f,0.434993774f,0.44872582f,0.4570705f,0.488616109f,0.498619497f,0.517385364f,0.539522648f,0.559135199f,0.578835309f,0.599637926f,0.61464864f,0.634190857f,0.645305634f,0.663331449f,0.678863645f,0.70550561f,0.735663652f,0.75962925f,0.781392932f,0.803540945f,0.826911211f,0.845805883f,0.868163943f,0.858613372f};
const float mid_xi[50] = {2.30862975f,2.31203675f,2.30836654f,2.2910428f,2.28280616f,2.25802898f,2.23953009f,2.20776558f,2.17474651f,2.14325619f,2.09463429f,2.05621099f,2.01322603f,1.9756254f,1.92894197f,1.90149999f,1.87208319f,1.8423841f,1.82055366f,1.80390477f,1.77762008f,1.78064048f,1.76262879f,1.75207877f,1.76384783f,1.74490249f,1.7394774f,1.74821246f,1.7419163f,1.7248106f,1.73516595f,1.72039092f,1.72484112f,1.70944512f,1.70968342f,1.70021284f,1.69272518f,1.68856502f,1.67659867f,1.67672658f,1.65691698f,1.66447818f,1.64837074f,1.64891672f,1.64325857f,1.63886857f,1.63901496f,1.63399601f,1.63014078f,1.63684392f};
const float mid_lam[50] = {0.209727734f,0.39411512f,0.565520823f,0.714401364f,0.865485489f,0.992061377f,1.13829625f,1.23815072f,1.33916271f,1.43927395f,1.54443359f,1.6219492f,1.73110092f,1.81708217f,1.94206548f,2.05158186f,2.17177129f,2.2916553f,2.40479493f,2.53601217f,2.62118626f,2.79062414f,2.90139294f,3.01984096f,3.18216753f,3.28354669f,3.39830399f,3.576756f,3.72559762f,3.79785442f,3.98067141f,4.09851313f,4.23647165f,4.33414698f,4.47798538f,4.59723425f,4.73182964f,4.85920906f,4.9989872f,5.13154268f,5.27318859f,5.34935141f,5.50212288f,5.63386965f,5.76355648f,5.89360476f,6.02578783f,6.16431379f,6.30367661f,6.56773615f};
const float high_gains[6] = {0.25f,0.5f,1.0f,1.5f,2.0f,4.0f};
const float high_info_weights[6] = {1.0f,1.0f,1.0f,1.0f,1.0f,1.0f};
const float high_dt[50] = {0.357200921f,0.359866589f,0.363810629f,0.361162126f,0.362017155f,0.355638266f,0.353515208f,0.344310194f,0.333406597f,0.323055536f,0.310992837f,0.297717214f,0.28505969f,0.274906546f,0.261672676f,0.254954726f,0.24700442f,0.238355845f,0.230988145f,0.225924328f,0.220134377f,0.217606574f,0.213131443f,0.209970757f,0.208617762f,0.204525352f,0.20228155f,0.201701477f,0.200309694f,0.196005777f,0.196550116f,0.194243729f,0.192949116f,0.190120012f,0.189405113f,0.187173128f,0.185846105f,0.184393197f,0.182766005f,0.18185325f,0.179189727f,0.179118291f,0.175856724f,0.175530866f,0.174162552f,0.173070326f,0.172519475f,0.171451494f,0.170422167f,0.171142146f};
const float high_p[50] = {0.0330578908f,0.0666262656f,0.0878002048f,0.102007642f,0.112341702f,0.120210394f,0.12743324f,0.136086911f,0.145701557f,0.156875163f,0.167421415f,0.180569679f,0.192539543f,0.205435246f,0.218502939f,0.232348621f,0.24419269f,0.256426215f,0.271044493f,0.284500241f,0.300227582f,0.311343521f,0.32551536f,0.339564919f,0.355165362f,0.367053062f,0.389219284f,0.400999367f,0.407929897f,0.436160505f,0.444748163f,0.461233437f,0.481230915f,0.498532057f,0.516372204f,0.534972847f,0.548426032f,0.565907001f,0.575762331f,0.591896892f,0.606066704f,0.630618334f,0.659113765f,0.681383491f,0.701940477f,0.722613692f,0.745028973f,0.76271224f,0.784385681f,0.773636341f};
const float high_xi[50] = {2.48950553f,2.49214482f,2.48420596f,2.45885801f,2.435184f,2.38985085f,2.339849f,2.28321552f,2.22910643f,2.18099737f,2.11842394f,2.07411766f,2.02230883f,1.98241806f,1.92867851f,1.89740503f,1.86230052f,1.82975423f,1.80277705f,1.78121901f,1.75176632f,1.7480216f,1.72432303f,1.70840275f,1.71246707f,1.68975234f,1.67921078f,1.68231666f,1.67119062f,1.65269017f,1.65754759f,1.64026308f,1.64070463f,1.62398612f,1.62038589f,1.6089654f,1.59865749f,1.59266317f,1.57813287f,1.57672155f,1.55468535f,1.56138241f,1.54295266f,1.54190958f,1.53400612f,1.52836418f,1.52599442f,1.51971352f,1.51363683f,1.51784456f};
const float high_lam[50] = {0.162238136f,0.280636042f,0.396514922f,0.501807988f,0.616665125f,0.715893745f,0.83717525f,0.93211031f,1.02816188f,1.12881148f,1.23186398f,1.31550634f,1.42180467f,1.51041627f,1.62877476f,1.73541462f,1.84858763f,1.96443069f,2.0700748f,2.19351125f,2.27389908f,2.43292093f,2.53504229f,2.64310455f,2.78996396f,2.88358521f,2.98654652f,3.15007567f,3.28551173f,3.35341907f,3.51966929f,3.62825537f,3.75285387f,3.84376478f,3.97365999f,4.08353138f,4.20594025f,4.32347584f,4.45120096f,4.57465696f,4.70427799f,4.77524662f,4.91549158f,5.03764105f,5.15608597f,5.27735853f,5.39761114f,5.52701187f,5.65511608f,5.90442276f};
const float fallback_gains[6] = {0.25f,0.5f,1.0f,1.5f,2.0f,4.0f};
const float fallback_info_weights[6] = {1.0f,1.0f,1.0f,1.0f,1.0f,1.0f};
const float fallback_dt[50] = {0.267018259f,0.267333567f,0.267492652f,0.263753146f,0.265715808f,0.262451917f,0.265720487f,0.262472302f,0.25919202f,0.257573605f,0.254919827f,0.250911802f,0.248088688f,0.245760262f,0.241482571f,0.242185667f,0.240925312f,0.238183454f,0.235626087f,0.235361978f,0.23247622f,0.234599262f,0.232758939f,0.232158214f,0.23393321f,0.231364638f,0.230992272f,0.232858464f,0.233071849f,0.229480997f,0.231963575f,0.230671212f,0.230633318f,0.228378192f,0.228836298f,0.227323502f,0.226761147f,0.226074204f,0.225054458f,0.224874139f,0.222560599f,0.223195732f,0.220240325f,0.220690534f,0.219822168f,0.219265714f,0.219365433f,0.218803972f,0.218264446f,0.219932616f};
const float fallback_p[50] = {0.0220620409f,0.0452072546f,0.0668809339f,0.0876277089f,0.105997533f,0.122673757f,0.138003305f,0.154428869f,0.171019137f,0.188773781f,0.205366969f,0.224661976f,0.24207744f,0.260360152f,0.278468788f,0.297343791f,0.313663304f,0.330277056f,0.349641651f,0.36737138f,0.387875915f,0.402381122f,0.420654476f,0.43860653f,0.458215266f,0.473482072f,0.500652254f,0.515415668f,0.524562776f,0.558324397f,0.569157541f,0.588985324f,0.612627327f,0.633129179f,0.653980434f,0.675556779f,0.691370964f,0.711414695f,0.723111987f,0.741453171f,0.757551193f,0.784434319f,0.814997256f,0.838848233f,0.860716343f,0.882460713f,0.905650139f,0.92397964f,0.945925713f,0.936760247f};
const float fallback_xi[50] = {2.08953309f,2.0955596f,2.09591103f,2.08459592f,2.08644152f,2.07296944f,2.07129502f,2.05826402f,2.04671264f,2.04102421f,2.01921439f,2.00879288f,1.99217772f,1.98110056f,1.95855713f,1.95330632f,1.94212508f,1.93081164f,1.9214617f,1.91722822f,1.89957523f,1.91233969f,1.89950132f,1.89390564f,1.90960836f,1.89429605f,1.89119875f,1.90400589f,1.90008688f,1.88555038f,1.89819014f,1.88592768f,1.892097f,1.87901461f,1.88063955f,1.87334573f,1.8670361f,1.86519372f,1.85425937f,1.85673213f,1.83756876f,1.8474921f,1.83201742f,1.83467829f,1.8298806f,1.82741499f,1.82842958f,1.82532167f,1.8222065f,1.83145678f};
const float fallback_lam[50] = {0.171423599f,0.333348215f,0.490690082f,0.636472046f,0.794652998f,0.935839117f,1.10463381f,1.23870587f,1.37291455f,1.51289928f,1.65490365f,1.77054524f,1.91334009f,2.0331111f,2.18936706f,2.3294611f,2.4768393f,2.62595534f,2.76238108f,2.91923642f,3.02321315f,3.22208786f,3.35146022f,3.48828697f,3.67129731f,3.78820419f,3.91691136f,4.1180048f,4.28391695f,4.3679142f,4.56966782f,4.70268106f,4.85483837f,4.96560955f,5.12327242f,5.25641775f,5.40351439f,5.54527807f,5.69740105f,5.84402657f,5.99725819f,6.08354521f,6.24774599f,6.39214706f,6.53134871f,6.6731658f,6.81394196f,6.96398687f,7.11129045f,7.39029408f};
const Parameters models[4] = {
    {0.293418229f,low_gains,low_info_weights,low_dt,low_p,low_xi,low_lam,4.0f,false,true},
    {0.388466954f,mid_gains,mid_info_weights,mid_dt,mid_p,mid_xi,mid_lam,4.0f,false,true},
    {0.428502321f,high_gains,high_info_weights,high_dt,high_p,high_xi,high_lam,1.0f,true,false},
    {0.327994645f,fallback_gains,fallback_info_weights,fallback_dt,fallback_p,fallback_xi,fallback_lam,1.0f,false,false},
};

int main() {
    Input input;
    const int n = input.integer(), k = input.integer(), batch = input.integer();
    if (n <= 0 || k <= 0 || k >= n || batch <= 0) return 1;
    input.real();
    const int m = n-k;
    std::vector<std::vector<int>> checks(m), info_checks(m);
    bool systematic = true;
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            int bit = input.integer();
            if (bit) {
                checks[row].push_back(col);
                if (col < k) info_checks[row].push_back(col);
            }
            if (col >= k && bit != (col == k+row)) systematic = false;
        }
    }
    std::vector<float> observations(static_cast<size_t>(batch)*n);
    for (float& value : observations) value = input.real();
    const Parameters& par = (2*k == n) ? models[0] :
                            (3*k == 2*n) ? models[1] :
                            (4*k == 3*n && systematic) ? models[2] : models[3];
    const int dimensions = par.reduced ? k : n;
    struct EnergyShape {
        float syndrome, curve, memory, strength, channel_cap, damping;
    };
    constexpr EnergyShape shapes[4] = {{0.500000f, 0.250000f, 0.600000f, 0.900000f, 2.000000f, 0.000000f},
        {0.600000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f},
        {0.000000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f},
        {0.000000f, 0.000000f, 0.000000f, 1.000000f, 0.000000f, 0.000000f}};
    const int rate_index = 2 * k == n ? 0 : 3 * k == 2 * n ? 1 : par.reduced ? 2 : 3;
    const EnergyShape shape = shapes[rate_index];
    std::vector<float> r(n), drive(n), best_x(n);
    std::vector<std::vector<float>> check_memory;
    if (shape.memory) check_memory.assign(restarts, std::vector<float>(m, 0.f));
    std::vector<std::vector<float>> x(restarts,std::vector<float>(dimensions));
#if MODEL
    std::vector<std::vector<float>> y(restarts,std::vector<float>(dimensions,0.f));
#endif
    std::vector<float> field(dimensions);
    std::vector<float> soft(n), prefix(n+1), suffix(n+1);
    std::string output;
    output.reserve(static_cast<size_t>(batch)*n*2);
    for (int word = 0; word < batch; ++word) {
        float scale = 0;
        for (int i = 0; i < n; ++i)
            scale += std::abs(observations[static_cast<size_t>(word)*n+i]);
        scale = std::max(scale/n,1e-8f);
        for (int i = 0; i < n; ++i)
            r[i] = observations[static_cast<size_t>(word)*n+i]/scale;
        for (int i = 0; i < n; ++i)
            drive[i] = shape.channel_cap ? std::clamp(r[i], -shape.channel_cap, shape.channel_cap) : r[i];
        for (int attempt = 0; attempt < restarts; ++attempt) {
            if (shape.memory) std::fill(check_memory[attempt].begin(), check_memory[attempt].end(), 0.f);
#if MODEL
            std::fill(y[attempt].begin(),y[attempt].end(),0.f);
#endif
            for (int i = 0; i < dimensions; ++i)
                x[attempt][i] = .8f*std::tanh(par.init_gain*par.gains[attempt]*r[i]);
        }
        double best_energy = 1e300;
        auto select_candidate = [&](int attempt) {
            const auto& state = x[attempt];
            double energy = 0.;
            for (int i = 0; i < dimensions; ++i)
                energy -= static_cast<double>(r[i])*(state[i] >= 0 ? 1. : -1.);
            if (par.reduced) {
                for (int row = 0; row < m; ++row) {
                    int product = 1;
                    for (int col : info_checks[row]) product *= (state[col] >= 0 ? 1 : -1);
                    energy -= static_cast<double>(r[k+row])*product;
                }
            } else {
#if SELECTION_STYLE
                if (systematic) {
                    for (int i=k;i<n;++i)
                        energy += static_cast<double>(r[i])*(state[i]>=0?1.:-1.);
                    for (int row=0;row<m;++row) {
                        int product=1;
                        for(int col:info_checks[row]) product*=state[col]>=0?1:-1;
                        energy-=static_cast<double>(r[k+row])*product;
                    }
                } else {
#endif
                for (const auto& row : checks) {
                    int product = 1;
                    for (int col : row) product *= (state[col] >= 0 ? 1 : -1);
                    energy += par.selection_weight*(product < 0);
                }
#if SELECTION_STYLE
                }
#endif
            }
            if (energy < best_energy) {
                best_energy = energy;
                std::copy(state.begin(),state.end(),best_x.begin());
            }
        };
        for (int t = 0; t < steps; ++t) {
            for (int attempt = 0; attempt < restarts; ++attempt) {
                auto& state = x[attempt];
                std::fill(field.begin(),field.end(),0.f);
                if (par.reduced) {
#if REDUCED_SOFT
                    const float progress = static_cast<float>(t)/static_cast<float>(steps-1);
                    const float beta = SOFT_BETA+(SOFT_BETA_END-SOFT_BETA)*progress;
                    const float mix = HARD_MIX+(HARD_MIX_END-HARD_MIX)*progress;
                    for (int row=0; row<m; ++row) {
                        const auto& cols=info_checks[row];
                        int count=static_cast<int>(cols.size());
                        int hard=1;
                        prefix[0]=1.f;
                        for(int j=0;j<count;++j) {
                            float v=state[cols[j]];
                            soft[j] = std::clamp(beta*v + shape.curve*v*(1.f-v*v),-1.f,1.f);
                            prefix[j+1]=prefix[j]*soft[j];
                            hard*=v>=0?1:-1;
                        }
                        float modifier = 1.f;
                        if (shape.syndrome)
                            modifier = 1.f / (1.f + shape.syndrome * std::copysign(1.f, r[k+row]) * prefix[count]);
                        if (shape.memory) {
                            float &history = check_memory[attempt][row];
                            history = .88f * history + .12f * (hard * r[k+row] < 0.f ? 1.f : 0.f);
                            modifier *= 1.f + shape.memory * history;
                        }
                        suffix[count]=1.f;
                        for(int j=count-1;j>=0;--j) suffix[j]=suffix[j+1]*soft[j];
                        for(int j=0;j<count;++j) {
                            float c=prefix[j]*suffix[j+1];
                            const float v = state[cols[j]];
                            const float slope = 1.f + shape.curve * (1.f - 3.f * v * v);
                            field[cols[j]] += r[k+row]*modifier*((1.f-mix)*c*slope + mix*hard*(v>=0?1.f:-1.f));
                        }
                    }
#else
                    for (int row = 0; row < m; ++row) {
                        int product = 1;
                        for (int col : info_checks[row]) product *= (state[col] >= 0 ? 1 : -1);
                        for (int col : info_checks[row])
                            field[col] += static_cast<float>(product*(state[col] >= 0 ? 1 : -1))*r[k+row];
                    }
#endif
                } else {
#if MODEL
                    const float progress = static_cast<float>(t)/static_cast<float>(steps-1);
                    const float beta = SOFT_BETA+(SOFT_BETA_END-SOFT_BETA)*progress;
                    const float mix = HARD_MIX+(HARD_MIX_END-HARD_MIX)*progress;
                    for (int row_id = 0; row_id < m; ++row_id) {
                        const auto &row = checks[row_id];
                        const int count = static_cast<int>(row.size());
                        int hard = 1;
                        prefix[0] = 1.f;
                        for (int j=0;j<count;++j) {
                            float v=state[row[j]];
                            soft[j] = std::clamp(beta*v + shape.curve*v*(1.f-v*v),-1.f,1.f);
                            prefix[j+1]=prefix[j]*soft[j];
                            hard*=v>=0?1:-1;
                        }
                        float modifier = 1.f;
                        if (shape.syndrome) modifier = 1.f / (1.f + shape.syndrome * prefix[count]);
                        if (shape.memory) {
                            float &history = check_memory[attempt][row_id];
                            history = .88f * history + .12f * (hard < 0 ? 1.f : 0.f);
                            modifier *= 1.f + shape.memory * history;
                        }
                        suffix[count] = 1.f;
                        for(int j=count-1;j>=0;--j) suffix[j]=suffix[j+1]*soft[j];
                        for(int j=0;j<count;++j) {
                            const float c=prefix[j]*suffix[j+1];
                            const float v = state[row[j]];
                            const float slope = 1.f + shape.curve * (1.f - 3.f * v * v);
                            field[row[j]] += modifier*((1.f-mix)*c*slope + mix*hard*(v>=0?1.f:-1.f));
                        }
                    }
#else
                    for (const auto& row : checks) {
                        int product = 1;
                        for (int col : row) product *= (state[col] >= 0 ? 1 : -1);
                        for (int col : row)
                            field[col] += static_cast<float>(product*(state[col] >= 0 ? 1 : -1));
                    }
#endif
                }
                for (int i = 0; i < dimensions; ++i) {
                    float weight = par.reduced ? 1.f : (i < k ? par.info_weights[attempt] : 1.f);
                    float coupling = (par.reduced ? par.penalty[t]/8.f : .5f*par.penalty[t]);
#if MODEL
                    float early_multiplier = 2*k == n ? 3.f-2.f*static_cast<float>(t)/49.f : 1.f;
                    float force = drive[i]+(par.reduced ? REDUCED_PENALTY : PENALTY_SCALE)*early_multiplier*coupling*shape.strength*weight*field[i];
                    if (par.reduced && !REDUCED_MOMENTUM) {
                        float value = state[i]+par.dt[t]*((par.pump[t]-1.f)*state[i]+par.xi[t]*(r[i]+coupling*weight*field[i]));
#if REDUCED_SOFT
                        value = state[i]+par.dt[t]*((par.pump[t]-1.f)*state[i]+par.xi[t]*force);
#endif
                        state[i] = std::clamp(value,-1.f,1.f);
                    } else {
                        float dt = par.dt[t]*STEP_SCALE;
                        float& momentum=y[attempt][i];
                        const float acceleration = (par.pump[t]-1.f)*state[i]+FORCE_SCALE*par.xi[t]*force;
                        const float y_next = shape.damping
                            ? (momentum + dt * acceleration) / (1.f + shape.damping * dt)
                            : momentum+dt*(acceleration-FRICTION*momentum);
                        float x_next = state[i]+dt*y_next;
                        if(x_next>1.f) {state[i]=1.f;momentum=0.f;}
                        else if(x_next< -1.f) {state[i]=-1.f;momentum=0.f;}
                        else {state[i]=x_next;momentum=y_next;}
                    }
#else
                    float force = r[i]+coupling*weight*field[i];
                    float value = state[i]+par.dt[t]*((par.pump[t]-1.f)*state[i]+par.xi[t]*force);
                    state[i] = std::clamp(value,-1.f,1.f);
#endif
                }
            }
            if ((par.path_selection && PATH_CHOICE) || (par.reduced && REDUCED_PATH))
                for (int attempt = 0; attempt < restarts; ++attempt) select_candidate(attempt);
        }
        if ((!par.path_selection || !PATH_CHOICE) && !(par.reduced && REDUCED_PATH))
            for (int attempt = 0; attempt < restarts; ++attempt) select_candidate(attempt);
        for (int i = 0; i < n; ++i) {
            int bit;
            if (i < k || !systematic) {
                bit = best_x[i] < 0 ? 1 : 0;
            } else {
                int product = 1;
                for (int col : info_checks[i-k]) product *= (best_x[col] >= 0 ? 1 : -1);
                bit = product < 0 ? 1 : 0;
            }
            output.push_back(bit ? '1' : '0');
            output.push_back(i+1 == n ? '\n' : ' ');
        }
    }
    fwrite(output.data(),1,output.size(),stdout);
}
