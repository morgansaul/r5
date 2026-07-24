// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC
//
// ===========================================================================
// Modified into a GPU "wild/wild" closest-pair finder for two lists of secp256k1 public keys.
//
//   Given List A and List B (compressed pubkeys, unknown private scalars),
//   find the UNIQUE pair (a in A, b in B) whose scalars are closest (expected
//   distance ~2^75..2^80) and output the two matching compressed public keys.
//   NO private key is ever recovered.
//
// Why this works (Wild/Wild collision): every public key seeds a "wild"
// kangaroo (there is no more TAME kangaroo / known target - every scalar is
// unknown). All kangaroos use the same deterministic jump function, so a
// kangaroo started at Pa=ka*G and one started at Pb=kb*G, if ka and kb are
// close, will merge onto a common trajectory and eventually emit the SAME
// distinguished point (DP). At that DP: Pa + da*G == Pb + db*G, so
//     ka - kb = db - da
// - the scalar difference falls straight out of the two accumulated jump
// distances, without ever knowing ka or kb. Random (non-close) pairs also
// collide eventually but yield huge, effectively random |delta| ~2^256, which
// is filtered out by a magnitude threshold. Since the client confirms exactly
// one close pair exists, the first below-threshold, EC-verified collision is
// the answer.
//
// What changed vs upstream RCKangaroo, and why - see GpuKang.cpp/RCGpuCore.cu
// file headers for the GPU-side seeding/DP changes. On the host side (this
// file):
//   - Loads two files of compressed/uncompressed pubkeys instead of one
//     -pubkey (malformed lines are skipped, matching the sample listB.txt
//     which contains a few "ERROR:" lines).
//   - DBRec's payload is now (origin id, signed distance) instead of
//     (distance, tame/wild1/wild2 type).
//   - Collision_SOTA (private-key recovery for one known target) is replaced
//     by VerifyAndRecord: reconstructs the two kangaroos' SIGNED distances
//     (the GPU kernel's own distance convention, unchanged - see note in
//     UnpackSignedDist), computes delta = dB-dA, rejects anything above the
//     "close pair" magnitude threshold, and EC-verifies (Pa-Pb == delta*G,
//     trying both signs to cover the X-only DP-matching mirror ambiguity)
//     before accepting - this also means a stray 96-bit DP-identity match
//     between two unrelated candidates can never be misreported as the
//     answer.
//   - Output is the two matching compressed public keys (CLOSEST_PAIR.txt),
//     never a private key.
//   - Includes a -selftest mode that plants a single known close pair in
//     synthetic lists and runs the exact same GPU pipeline, so correctness
//     can be checked on the target machine before committing to the real,
//     possibly very long, search over the real lists.
// ===========================================================================


#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>

#include "cuda_runtime.h"
#include "cuda.h"

#include "defs.h"
#include "utils.h"
#include "GpuKang.h"


EcJMP EcJumps1[JMP_CNT];
EcJMP EcJumps2[JMP_CNT];
EcJMP EcJumps3[JMP_CNT];

RCGpuKang* GpuKangs[MAX_GPU_CNT];
int GpuCnt;
volatile long ThrCnt;
volatile bool gSolved;

Ec ec;

CriticalSection csAddPoints;
u8* pPntList;
u8* pPntList2;
volatile int PntIndex;
TFastBase db;

volatile u64 TotalOps; //total jumps performed system-wide, all GPUs, all windows
u32 gTotalErrors;

u32 gDP;
u32 gRange;
u8 gGPUs_Mask[MAX_GPU_CNT];
int gWindowRounds; //STEP_CNT-sized kernel rounds to run per candidate window before rotating
double gMax;        //optional safety cap: stop after gMax * expected-single-pair-ops jumps
bool gIsOpsLimit;

std::string gFileA, gFileB, gOutFile;
bool gSelfTest;
int gStCount;      //selftest: keys per list
int gStDistBits;    //selftest: bit-size of the planted close-pair distance

//Optional rhythmic / fixed-linear-walk mode (-linear -astep <hex> -bstep <hex>).
//These are read by GpuKang.cpp (declared extern there). gLinStep*_pnt are
//derived from gAStep/gBStep once, just before the GPUs are prepared.
bool gLinearMode = false;
bool gHaveAStep = false, gHaveBStep = false;
EcInt gAStep, gBStep;                  // A_step, B_step magnitudes (from command line, hex)
EcPoint gLinStepA_pnt, gLinStepB_pnt;  // A_step*G , (-B_step)*G

//two-list candidate pool: List A occupies indices [0, gPntA.size()), origin = index.
//List B is tagged with the high bit set (see MakeOrigin).
std::vector<std::string> gHexA, gHexB;
std::vector<EcPoint> gPntA, gPntB;
std::vector<TCandidate> gCandidates; //combined pool fed to the GPUs (A ++ B)

u32 gResA = 0, gResB = 0; //result: gHexA[gResA] / gHexB[gResB]

EcInt gThreshold; //accept a collision only if |delta| < gThreshold

//---------------------------------------------------------------------------
// DP record payload stored in the host DP database (TFastBase).
// Layout matches DB_REC_LEN=32 exactly like upstream: 9-byte find-key (part of
// the 12-byte X identity) + 23-byte payload. Payload here is origin(4B) +
// signed distance(19B), replacing upstream's distance(22B)+type(1B).
//---------------------------------------------------------------------------
#pragma pack(push, 1)
struct DBRec
{
	u8 x[12];
	u8 origin[4];
	u8 dist[19];
};
#pragma pack(pop)

#define LIST_BIT	0x80000000u
static inline u32 MakeOrigin(int list, u32 idx) { return (list ? LIST_BIT : 0) | (idx & 0x7FFFFFFFu); }
static inline int OriginList(u32 o) { return (o & LIST_BIT) ? 1 : 0; }
static inline u32 OriginIdx(u32 o) { return o & 0x7FFFFFFFu; }

static EcPoint NegatePoint(EcPoint p) { p.y.NegModP(); return p; }

//Reconstructs a GPU kangaroo's accumulated distance as a genuinely SIGNED
//EcInt. The GPU kernel accumulates distance with Add192to192/Sub192from192
//depending on point y-parity (INV_FLAG) - this is the unmodified upstream
//convention (see RCGpuCore.cu ProcessJumpDistance) and can legitimately go
//negative, so this is NOT the same as "always-positive" - we must sign-extend
//exactly like upstream's Collision_SOTA did for its 22-byte distance, just at
//our 19-byte truncation boundary (still generous headroom for the ~80-bit
//target range: 19 bytes = 152 bits).
static void UnpackSignedDist(const u8* raw19, EcInt& out)
{
	out.SetZero();
	memcpy(out.data, raw19, 19);
	if (raw19[18] == 0xFF)
		memset(((u8*)out.data) + 19, 0xFF, sizeof(out.data) - 19);
}

//---------------------------------------------------------------------------
void InitGpus()
{
	GpuCnt = 0;
	int gcnt = 0;
	cudaGetDeviceCount(&gcnt);
	if (gcnt > MAX_GPU_CNT)
		gcnt = MAX_GPU_CNT;

	if (!gcnt)
		return;

	int drv, rt;
	cudaRuntimeGetVersion(&rt);
	cudaDriverGetVersion(&drv);
	char drvver[100];
	sprintf(drvver, "%d.%d/%d.%d", drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);

	printf("CUDA devices: %d, CUDA driver/runtime: %s\r\n", gcnt, drvver);
	cudaError_t cudaStatus;
	for (int i = 0; i < gcnt; i++)
	{
		cudaStatus = cudaSetDevice(i);
		if (cudaStatus != cudaSuccess)
		{
			printf("cudaSetDevice for gpu %d failed!\r\n", i);
			continue;
		}

		if (!gGPUs_Mask[i])
			continue;

		cudaDeviceProp deviceProp;
		cudaGetDeviceProperties(&deviceProp, i);
		printf("GPU %d: %s, %.2f GB, %d CUs, cap %d.%d, PCI %d, L2 size: %d KB\r\n", i, deviceProp.name, ((float)(deviceProp.totalGlobalMem / (1024 * 1024))) / 1024.0f, deviceProp.multiProcessorCount, deviceProp.major, deviceProp.minor, deviceProp.pciBusID, deviceProp.l2CacheSize / 1024);

		if (deviceProp.major < 6)
		{
			printf("GPU %d - not supported, skip\r\n", i);
			continue;
		}

		cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);

		GpuKangs[GpuCnt] = new RCGpuKang();
		GpuKangs[GpuCnt]->CudaIndex = i;
		GpuKangs[GpuCnt]->persistingL2CacheMaxSize = deviceProp.persistingL2CacheMaxSize;
		GpuKangs[GpuCnt]->mpCnt = deviceProp.multiProcessorCount;
		GpuKangs[GpuCnt]->IsOldGpu = deviceProp.l2CacheSize < 16 * 1024 * 1024;
		GpuCnt++;
	}
	printf("Total GPUs for work: %d\r\n", GpuCnt);
}

#ifdef _WIN32
u32 __stdcall kang_thr_proc(void* data)
{
	RCGpuKang* Kang = (RCGpuKang*)data;
	Kang->Execute();
	InterlockedDecrement(&ThrCnt);
	return 0;
}
#else
void* kang_thr_proc(void* data)
{
	RCGpuKang* Kang = (RCGpuKang*)data;
	Kang->Execute();
	__sync_fetch_and_sub(&ThrCnt, 1);
	return 0;
}
#endif

void AddPointsToList(u32* data, int pnt_cnt, u64 ops_cnt)
{
	csAddPoints.Enter();
	if (PntIndex + pnt_cnt >= MAX_CNT_LIST)
	{
		csAddPoints.Leave();
		printf("DPs buffer overflow, some points lost, increase DP value!\r\n");
		return;
	}
	memcpy(pPntList + GPU_DP_SIZE * PntIndex, data, pnt_cnt * GPU_DP_SIZE);
	PntIndex += pnt_cnt;
	TotalOps += ops_cnt;
	csAddPoints.Leave();
}

//---------------------------------------------------------------------------
// Verifies a candidate DP collision between two DIFFERENT-list origins and,
// if it's a genuine close pair (below threshold and EC-verified), records it.
//---------------------------------------------------------------------------
bool VerifyAndRecord(u32 o1, const EcInt& d1, u32 o2, const EcInt& d2)
{
	int l1 = OriginList(o1), l2 = OriginList(o2);
	if (l1 == l2)
		return false; //need one candidate from A and one from B
	if (o1 == o2)
		return false; //same original candidate, different kangaroo slot - not interesting

	u32 oA, oB; EcInt dA, dB;
	if (l1 == 0) { oA = o1; dA = d1; oB = o2; dB = d2; }
	else { oA = o2; dA = d2; oB = o1; dB = d1; }

	EcPoint PA = gPntA[OriginIdx(oA)];
	EcPoint PB = gPntB[OriginIdx(oB)];

	//ka - kb = dB - dA (both already signed correctly, see UnpackSignedDist)
	EcInt delta = dB;
	delta.Sub(dA);
	bool neg = (delta.data[4] >> 63) != 0;
	EcInt mag = delta;
	if (neg)
		mag.Neg();

	//Random (non-close) collisions give ~256-bit deltas; reject anything above
	//the expected "close pair" band. Chance a random delta lands below this is
	//astronomically small (~2^-(254-Range)), so this cannot misfire in practice.
	if (!mag.IsLessThanU(gThreshold))
		return false;

	//EC-verify: Pa - Pb must equal delta*G (try both signs - the DP match was
	//only on X, so kangaroo2 might have actually reached -Q rather than Q).
	EcPoint negPB = NegatePoint(PB);
	EcPoint lhs = Ec::AddPoints(PA, negPB);
	EcPoint rhs = Ec::MultiplyG(mag);
	if (neg)
		rhs = NegatePoint(rhs);
	if (lhs.IsEqual(rhs))
	{
		gResA = OriginIdx(oA);
		gResB = OriginIdx(oB);
		return true;
	}
	//try the mirror hypothesis (kangaroo2 reached -Q instead of Q)
	EcPoint rhs2 = NegatePoint(rhs);
	if (lhs.IsEqual(rhs2))
	{
		gResA = OriginIdx(oA);
		gResB = OriginIdx(oB);
		return true;
	}
	return false; //spurious 96-bit DP-identity collision between unrelated candidates
}

void CheckNewPoints()
{
	csAddPoints.Enter();
	if (!PntIndex)
	{
		csAddPoints.Leave();
		return;
	}

	int cnt = PntIndex;
	memcpy(pPntList2, pPntList, GPU_DP_SIZE * cnt);
	PntIndex = 0;
	csAddPoints.Leave();

	for (int i = 0; i < cnt; i++)
	{
		DBRec nrec;
		u8* p = pPntList2 + i * GPU_DP_SIZE;
		memcpy(nrec.x, p, 12);
		memcpy(nrec.dist, p + 16, 19);
		memcpy(nrec.origin, p + 40, 4);

		DBRec* pref = (DBRec*)db.FindOrAddDataBlock((u8*)&nrec);
		if (pref)
		{
			//in db we don't store the first 3 bytes (bucket), so restore them
			DBRec tmp_pref;
			memcpy(&tmp_pref, &nrec, 3);
			memcpy(((u8*)&tmp_pref) + 3, pref, sizeof(DBRec) - 3);
			pref = &tmp_pref;

			u32 o1, o2;
			memcpy(&o1, nrec.origin, 4);
			memcpy(&o2, pref->origin, 4);

			if (o1 == o2)
				continue; //same candidate re-emitting a DP, nothing new to learn

			EcInt d1, d2;
			UnpackSignedDist(nrec.dist, d1);
			UnpackSignedDist(pref->dist, d2);

			if (VerifyAndRecord(o1, d1, o2, d2))
			{
				gSolved = true;
				break;
			}
			//else: two unrelated candidates happen to share a 96-bit DP identity
			//prefix (astronomically rare) or a same-list collision - ignored.
		}
	}
}

void ShowStats(u64 tm_start)
{
	int speed = GpuKangs[0]->GetStatsSpeed();
	for (int i = 1; i < GpuCnt; i++)
		speed += GpuKangs[i]->GetStatsSpeed();

	u64 sec = (GetTickCount64() - tm_start) / 1000;
	u64 days = sec / (3600 * 24);
	int hours = (int)(sec - days * (3600 * 24)) / 3600;
	int min = (int)(sec - days * (3600 * 24) - hours * 3600) / 60;

	printf("MAIN: Speed: %d MKeys/s, Err: %d, DPs stored: %lluK, candidates: %d, Time: %llud:%02dh:%02dm\r\n",
		speed, gTotalErrors, db.GetBlockCnt() / 1000, (int)gCandidates.size(), days, hours, min);
}

//---------------------------------------------------------------------------
// Loads one file of compressed/uncompressed pubkeys, one per line. Malformed
// lines (e.g. the "ERROR:" lines present in the sample listB.txt) are skipped.
//---------------------------------------------------------------------------
bool LoadList(const std::string& fn, std::vector<std::string>& hex, std::vector<EcPoint>& pnts)
{
	FILE* fp = fopen(fn.c_str(), "rb");
	if (!fp)
	{
		printf("ERROR: cannot open %s\r\n", fn.c_str());
		return false;
	}
	char line[512];
	u64 total = 0, bad = 0;
	while (fgets(line, sizeof(line), fp))
	{
		int n = (int)strlen(line);
		while ((n > 0) && ((line[n - 1] == '\n') || (line[n - 1] == '\r') || (line[n - 1] == ' ') || (line[n - 1] == '\t')))
			line[--n] = 0;
		if (!n)
			continue;
		total++;
		EcPoint p;
		if (!p.SetHexStr(line))
		{
			bad++;
			if (bad <= 5)
				printf("  skipping malformed line %llu in %s: \"%s\"\r\n", (unsigned long long)total, fn.c_str(), line);
			continue;
		}
		hex.push_back(line);
		pnts.push_back(p);
	}
	fclose(fp);
	printf("[+] Loaded %llu keys from %s (%llu malformed lines skipped)\r\n", (unsigned long long)pnts.size(), fn.c_str(), (unsigned long long)bad);
	return !pnts.empty();
}

void BuildCandidatePool()
{
	gCandidates.clear();
	gCandidates.reserve(gPntA.size() + gPntB.size());
	for (size_t i = 0; i < gPntA.size(); i++)
	{
		TCandidate c; c.p = gPntA[i]; c.origin = MakeOrigin(0, (u32)i);
		gCandidates.push_back(c);
	}
	for (size_t i = 0; i < gPntB.size(); i++)
	{
		TCandidate c; c.p = gPntB[i]; c.origin = MakeOrigin(1, (u32)i);
		gCandidates.push_back(c);
	}
}

//---------------------------------------------------------------------------
// Builds the jump table for the given range. Distances are NOT forced even
// (unlike upstream single-target RCKangaroo): the two lists have arbitrary,
// independent scalar parities, so forcing even jumps would make an
// opposite-parity close pair unreachable.
//---------------------------------------------------------------------------
void BuildJumps(int range)
{
	EcInt minjump, t;
	minjump.Set(1);
	minjump.ShiftLeft(range / 2 + 3);
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps1[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps1[i].dist.Add(t);
		EcJumps1[i].p = ec.MultiplyG(EcJumps1[i].dist);
	}

	minjump.Set(1);
	minjump.ShiftLeft(range - 10); //large jumps for L1S2 loops. Must be almost RANGE_BITS
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps2[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps2[i].dist.Add(t);
		EcJumps2[i].p = ec.MultiplyG(EcJumps2[i].dist);
	}

	minjump.Set(1);
	minjump.ShiftLeft(range - 10 - 2); //large jumps for loops >2
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps3[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps3[i].dist.Add(t);
		EcJumps3[i].p = ec.MultiplyG(EcJumps3[i].dist);
	}
}

void ReportResult()
{
	printf("\r\n==================== CLOSEST PAIR FOUND ====================\r\n");
	printf("List A pubkey: %s\r\n", gHexA[gResA].c_str());
	printf("List B pubkey: %s\r\n", gHexB[gResB].c_str());
	printf("==============================================================\r\n");

	FILE* fp = fopen(gOutFile.c_str(), "w");
	if (fp)
	{
		//README output spec: the two matching compressed public keys, nothing else.
		fprintf(fp, "%s\n", gHexA[gResA].c_str());
		fprintf(fp, "%s\n", gHexB[gResB].c_str());
		fclose(fp);
		printf("[+] Written to %s\r\n", gOutFile.c_str());
	}
	else
		printf("WARNING: could not write %s\r\n", gOutFile.c_str());
}

//---------------------------------------------------------------------------
// Runs the search until gSolved or (optionally) an operations safety cap.
// Returns true if a closest pair was found.
//---------------------------------------------------------------------------
bool RunClosestPairSearch(int Range, int DP, int WindowRounds)
{
	if ((Range < 8) || (Range > 170))
	{
		printf("Unsupported Range value (%d)!\r\n", Range);
		return false;
	}
	if ((DP < 8) || (DP > 60))
	{
		printf("Unsupported DP value (%d)!\r\n", DP);
		return false;
	}

	printf("\r\nStarting closest-pair search: Range %d bits, DP %d, candidates %d (A:%d, B:%d)\r\n",
		Range, DP, (int)gCandidates.size(), (int)gPntA.size(), (int)gPntB.size());

	if (gLinearMode)
	{
		//Precompute the fixed step points once: List A steps by +A_step*G, List B
		//by -B_step*G (B_step*G with y negated so adding it subtracts B_step).
		gLinStepA_pnt = ec.MultiplyG(gAStep);
		gLinStepB_pnt = ec.MultiplyG(gBStep);
		gLinStepB_pnt.y.NegModP();
		char sa[100], sb[100];
		gAStep.GetHexStr(sa); gBStep.GetHexStr(sb);
		printf("LINEAR mode: List A walks +A_step (0x%s), List B walks -B_step (0x%s), fixed for whole run\r\n", sa, sb);
		printf("  (deterministic walk; assumes the matching distance = n*A_step + m*B_step, n,m >= 0, per client)\r\n");
	}
	else
		printf("PSEUDORANDOM mode: SOTA kangaroo walk\r\n");

	//accept only |delta| < 2^(Range+2): random collisions give ~256-bit deltas,
	//so the chance one lands below this bound is ~2^-(254-Range) - negligible.
	gThreshold.Set(1);
	gThreshold.ShiftLeft(Range + 2);

	SetRndSeed(GetTickCount64());
	TotalOps = 0;
	PntIndex = 0;
	gTotalErrors = 0;
	gIsOpsLimit = false;
	db.Clear();

	BuildJumps(Range);

	u64 kang_cnt_per_gpu[MAX_GPU_CNT];
	u64 total_kangs = 0;
	for (int i = 0; i < GpuCnt; i++)
	{
		kang_cnt_per_gpu[i] = GpuKangs[i]->CalcKangCnt();
		total_kangs += kang_cnt_per_gpu[i];
	}
	printf("Total kangaroo hardware slots across %d GPU(s): %llu (candidates cycle through them in windows of that size)\r\n", GpuCnt, (unsigned long long)total_kangs);

	for (int i = 0; i < GpuCnt; i++)
		if (!GpuKangs[i]->Prepare(Range, DP, EcJumps1, EcJumps2, EcJumps3))
		{
			GpuKangs[i]->Failed = true;
			printf("GPU %d Prepare failed\r\n", GpuKangs[i]->CudaIndex);
		}

	//Split the combined candidate pool across GPUs WEIGHTED by each GPU's own
	//kangaroo-slot capacity (CalcKangCnt()), not by equal count. On a
	//homogeneous fleet this reduces to the same equal split as before; on a
	//mixed fleet (different GPU models), it avoids handing a slower GPU the
	//same candidate count as a faster one. A GPU whose Prepare() failed gets
	//weight 0, so its share is redistributed to the working GPUs instead of
	//being silently left unsearched forever (its thread would otherwise exit
	//immediately with 0 assigned candidates and never revisit them).
	//A DP collision is caught by the shared host DP database regardless of
	//which GPU (or which window) produced either half of it, so this split
	//does not affect correctness, only throughput distribution.
	u64 usable_kangs = 0;
	for (int i = 0; i < GpuCnt; i++)
		if (!GpuKangs[i]->Failed)
			usable_kangs += kang_cnt_per_gpu[i];
	if (!usable_kangs)
		printf("ERROR: no working GPUs to assign candidates to\r\n");

	int total_cand = (int)gCandidates.size();
	u64 cum_weight = 0;
	int prev_end = 0;
	for (int i = 0; i < GpuCnt; i++)
	{
		if (GpuKangs[i]->Failed || !usable_kangs)
		{
			GpuKangs[i]->SetCandidates(NULL, 0, WindowRounds);
			continue;
		}
		cum_weight += kang_cnt_per_gpu[i];
		int end = (int)((u64)total_cand * cum_weight / usable_kangs);
		if (end > total_cand)
			end = total_cand;
		int begin = prev_end;
		if (end < begin)
			end = begin;
		if ((end == begin) && (begin < total_cand))
			end = begin + 1; //guarantee every working GPU gets >=1 candidate if any remain
		prev_end = end;
		GpuKangs[i]->SetCandidates(&gCandidates[begin], end - begin, WindowRounds);
	}

	u64 tm0 = GetTickCount64();
	printf("GPUs started...\r\n");

#ifdef _WIN32
	HANDLE thr_handles[MAX_GPU_CNT];
#else
	pthread_t thr_handles[MAX_GPU_CNT];
#endif

	u32 ThreadID;
	gSolved = false;
	ThrCnt = GpuCnt;
	for (int i = 0; i < GpuCnt; i++)
	{
#ifdef _WIN32
		thr_handles[i] = (HANDLE)_beginthreadex(NULL, 0, kang_thr_proc, (void*)GpuKangs[i], 0, &ThreadID);
#else
		pthread_create(&thr_handles[i], NULL, kang_thr_proc, (void*)GpuKangs[i]);
#endif
	}

	double MaxTotalOps = 0.0;
	if (gMax > 0)
		MaxTotalOps = gMax * 1.15 * pow(2.0, Range / 2.0) * (double)total_cand;

	u64 tm_stats = GetTickCount64();
	while (!gSolved)
	{
		CheckNewPoints();
		Sleep(10);
		if (GetTickCount64() - tm_stats > 10 * 1000)
		{
			ShowStats(tm0);
			tm_stats = GetTickCount64();
		}
		if ((MaxTotalOps > 0.0) && ((double)TotalOps > MaxTotalOps))
		{
			gIsOpsLimit = true;
			printf("Operations limit reached, stopping without a result\r\n");
			break;
		}
	}

	printf("Stopping work ...\r\n");
	for (int i = 0; i < GpuCnt; i++)
		GpuKangs[i]->Stop();
	while (ThrCnt)
		Sleep(10);
	for (int i = 0; i < GpuCnt; i++)
	{
#ifdef _WIN32
		CloseHandle(thr_handles[i]);
#else
		pthread_join(thr_handles[i], NULL);
#endif
	}

	return gSolved;
}

//---------------------------------------------------------------------------
// Self-test: plants a single known close pair inside synthetic lists and runs
// the exact same GPU pipeline used for the real search, then checks the
// reported pair matches exactly what was planted. Run this BEFORE trusting
// the real, possibly very long, search over the real lists.
//---------------------------------------------------------------------------
int SelfTest()
{
	printf("\r\n===== SELF-TEST =====\r\n");
	//The self-test plants a RANDOM close-pair distance, which will generally not
	//satisfy distance = n*A_step + m*B_step, so linear mode could never find it.
	//Force pseudorandom mode here - the self-test validates the pipeline, not the
	//user's step choice. (Linear mode is exercised on real runs with real steps.)
	gLinearMode = false;
	printf("Generating %d keys per list, planted distance = 2^%d..2^(%d+1)\r\n", gStCount, gStDistBits, gStDistBits);

	SetRndSeed(GetTickCount64());
	srand((unsigned int)GetTickCount64());
	gHexA.clear(); gHexB.clear(); gPntA.clear(); gPntB.clear();

	auto add_key = [](std::vector<std::string>& hex, std::vector<EcPoint>& pnts, EcInt k)
	{
		EcPoint p = ec.MultiplyG(k);
		char s[140];
		char* w = s;
		w += sprintf(w, "%02x", (p.y.data[0] & 1) ? 3 : 2);
		const u8* xb = (const u8*)p.x.data;
		for (int i = 31; i >= 0; i--)
			w += sprintf(w, "%02x", xb[i]);
		hex.push_back(s);
		pnts.push_back(p);
	};

	for (int i = 0; i < gStCount; i++) { EcInt k; k.RndBits(140); add_key(gHexA, gPntA, k); }
	for (int i = 0; i < gStCount; i++) { EcInt k; k.RndBits(140); add_key(gHexB, gPntB, k); }

	EcInt kb; kb.RndBits(140);
	EcInt delta; delta.Set(1); delta.ShiftLeft(gStDistBits);
	EcInt r; r.RndBits(gStDistBits); delta.Add(r);
	EcInt ka = kb; ka.Add(delta);

	int planted_a = rand() % gStCount;
	int planted_b = rand() % gStCount;
	{
		EcPoint p = ec.MultiplyG(ka);
		char s[140]; char* w = s; w += sprintf(w, "%02x", (p.y.data[0] & 1) ? 3 : 2);
		const u8* xb = (const u8*)p.x.data; for (int i = 31; i >= 0; i--) w += sprintf(w, "%02x", xb[i]);
		gPntA[planted_a] = p; gHexA[planted_a] = s;
	}
	{
		EcPoint p = ec.MultiplyG(kb);
		char s[140]; char* w = s; w += sprintf(w, "%02x", (p.y.data[0] & 1) ? 3 : 2);
		const u8* xb = (const u8*)p.x.data; for (int i = 31; i >= 0; i--) w += sprintf(w, "%02x", xb[i]);
		gPntB[planted_b] = p; gHexB[planted_b] = s;
	}

	printf("Planted close pair: A[%d] and B[%d]\r\n", planted_a, planted_b);

	BuildCandidatePool();
	bool found = RunClosestPairSearch(gStDistBits + 6, 12, 20);

	bool ok = found && ((int)gResA == planted_a) && ((int)gResB == planted_b);
	printf("Found: A[%u], B[%u]  =>  %s\r\n", gResA, gResB, ok ? "PASS" : "FAIL");
	if (found)
		ReportResult();
	return ok ? 0 : 1;
}

//---------------------------------------------------------------------------
bool ParseCommandLine(int argc, char* argv[])
{
	int ci = 1;
	while (ci < argc)
	{
		char* argument = argv[ci];
		ci++;
		if (strcmp(argument, "-gpu") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -gpu option\r\n"); return false; }
			char* gpus = argv[ci]; ci++;
			memset(gGPUs_Mask, 0, sizeof(gGPUs_Mask));
			for (int i = 0; i < (int)strlen(gpus); i++)
			{
				if ((gpus[i] < '0') || (gpus[i] > '9')) { printf("error: invalid value for -gpu option\r\n"); return false; }
				gGPUs_Mask[gpus[i] - '0'] = 1;
			}
		}
		else if (strcmp(argument, "-dp") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -dp option\r\n"); return false; }
			int val = atoi(argv[ci]); ci++;
			if ((val < 8) || (val > 60)) { printf("error: invalid value for -dp option\r\n"); return false; }
			gDP = val;
		}
		else if (strcmp(argument, "-range") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -range option\r\n"); return false; }
			int val = atoi(argv[ci]); ci++;
			if ((val < 8) || (val > 170)) { printf("error: invalid value for -range option\r\n"); return false; }
			gRange = val;
		}
		else if (strcmp(argument, "-window") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -window option\r\n"); return false; }
			gWindowRounds = atoi(argv[ci]); ci++;
			if (gWindowRounds < 1) { printf("error: invalid value for -window option\r\n"); return false; }
		}
		else if (strcmp(argument, "-a") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -a option\r\n"); return false; }
			gFileA = argv[ci]; ci++;
		}
		else if (strcmp(argument, "-b") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -b option\r\n"); return false; }
			gFileB = argv[ci]; ci++;
		}
		else if (strcmp(argument, "-o") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -o option\r\n"); return false; }
			gOutFile = argv[ci]; ci++;
		}
		else if (strcmp(argument, "-linear") == 0)
		{
			gLinearMode = true;
		}
		else if (strcmp(argument, "-astep") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -astep option\r\n"); return false; }
			if (!gAStep.SetHexStr(argv[ci])) { printf("error: invalid hex value for -astep option\r\n"); return false; }
			ci++;
			gHaveAStep = true;
		}
		else if (strcmp(argument, "-bstep") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -bstep option\r\n"); return false; }
			if (!gBStep.SetHexStr(argv[ci])) { printf("error: invalid hex value for -bstep option\r\n"); return false; }
			ci++;
			gHaveBStep = true;
		}
		else if (strcmp(argument, "-max") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -max option\r\n"); return false; }
			double val = atof(argv[ci]); ci++;
			if (val < 0.0) { printf("error: invalid value for -max option\r\n"); return false; }
			gMax = val;
		}
		else if (strcmp(argument, "-selftest") == 0)
		{
			gSelfTest = true;
		}
		else if (strcmp(argument, "-count") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -count option\r\n"); return false; }
			gStCount = atoi(argv[ci]); ci++;
			if (gStCount < 2) { printf("error: invalid value for -count option (must be >= 2)\r\n"); return false; }
		}
		else if (strcmp(argument, "-distbits") == 0)
		{
			if (ci >= argc) { printf("error: missed value after -distbits option\r\n"); return false; }
			gStDistBits = atoi(argv[ci]); ci++;
			if ((gStDistBits < 4) || (gStDistBits > 140)) { printf("error: invalid value for -distbits option (must be 4..140)\r\n"); return false; }
		}
		else
		{
			printf("error: unknown option %s\r\n", argument);
			return false;
		}
	}

	if (!gSelfTest)
	{
		if (gFileA.empty() || gFileB.empty())
		{
			printf("error: -a and -b are required (or use -selftest)\r\n");
			return false;
		}
		if (!gRange || !gDP)
		{
			printf("error: -range and -dp are required\r\n");
			return false;
		}
		if (gLinearMode)
		{
			if (!gHaveAStep || !gHaveBStep)
			{
				printf("error: -linear requires both -astep and -bstep\r\n");
				return false;
			}
			if (gAStep.IsZero() || gBStep.IsZero())
			{
				printf("error: -astep and -bstep must be non-zero\r\n");
				return false;
			}
		}
	}
	return true;
}

void Usage()
{
	printf("Usage:\r\n");
	printf("  RCKangaroo -a listA.txt -b listB.txt -range 80 -dp 24 [-gpu 0] [-window 100] [-o CLOSEST_PAIR.txt] [-max 5]\r\n");
	printf("  RCKangaroo -a listA.txt -b listB.txt -range 80 -dp 24 -linear -astep <hex> -bstep <hex>   (fixed linear-walk mode)\r\n");
	printf("  RCKangaroo -selftest [-count 2000] [-distbits 24]\r\n");
	printf("\r\n");
	printf("Finds the unique closest (a in A, b in B) scalar pair via GPU Wild/Wild collision.\r\n");
	printf("Outputs the two matching compressed public keys (no private key is recovered).\r\n");
	printf("\r\n");
	printf("-linear : deterministic walk instead of pseudorandom kangaroo. List A steps by\r\n");
	printf("          +A_step each jump, List B by -B_step. -astep/-bstep are hex scalars.\r\n");
	printf("          Only finds the pair if the true distance = n*A_step + m*B_step (n,m>=0).\r\n");
}

int main(int argc, char* argv[])
{
#ifdef _DEBUG
	_CrtSetDbgFlag(_CRTDBG_ALLOC_MEM_DF | _CRTDBG_LEAK_CHECK_DF);
#endif

	printf("********************************************************************************\r\n");
	printf("*      Wild/Wild Two-List Closest-Pair Finder - GPU (based on RCKangaroo)     *\r\n");
	printf("********************************************************************************\r\n\r\n");

	printf("Base engine (c) 2024 RetiredCoder, GPLv3: https://github.com/RetiredC\r\n");

#ifdef _WIN32
	printf("Windows version\r\n");
#else
	printf("Linux version\r\n");
#endif

	InitEc();
	gDP = 0;
	gRange = 0;
	gWindowRounds = 100;
	gMax = 0.0;
	gIsOpsLimit = false;
	gSelfTest = false;
	gStCount = 2000;
	gStDistBits = 24;
	gOutFile = "CLOSEST_PAIR.txt";
	memset(gGPUs_Mask, 1, sizeof(gGPUs_Mask));

	if (!ParseCommandLine(argc, argv))
	{
		Usage();
		DeInitEc();
		return 1;
	}

	InitGpus();
	if (!GpuCnt)
	{
		printf("No supported GPUs detected, exit\r\n");
		DeInitEc();
		return 1;
	}

	pPntList = (u8*)malloc(MAX_CNT_LIST * GPU_DP_SIZE);
	pPntList2 = (u8*)malloc(MAX_CNT_LIST * GPU_DP_SIZE);

	int rc = 0;
	if (gSelfTest)
	{
		rc = SelfTest();
	}
	else
	{
		if (!LoadList(gFileA, gHexA, gPntA) || !LoadList(gFileB, gHexB, gPntB))
		{
			rc = 1;
		}
		else
		{
			BuildCandidatePool();
			bool found = RunClosestPairSearch(gRange, gDP, gWindowRounds);
			if (found)
				ReportResult();
			else if (!gIsOpsLimit)
				printf("[!] Search ended without a result.\r\n");
			rc = found ? 0 : 1;
		}
	}

	for (int i = 0; i < GpuCnt; i++)
		delete GpuKangs[i];
	DeInitEc();
	free(pPntList2);
	free(pPntList);
	return rc;
}
