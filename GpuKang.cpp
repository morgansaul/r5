// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC
//
// Modified for the two-list wild/wild closest-pair search. What changed vs upstream RCKangaroo, and why:
//
//  - Prepare() no longer takes a target point. All GPU buffer allocation is
//    unchanged (it only ever depended on hardware-derived KangCnt), except one
//    addition: a KangOrigin buffer (device + host staging) that records which
//    input public key (list + index) currently occupies each kangaroo slot.
//
//  - The kangaroo count (KangCnt) is fixed by GPU geometry (SM count etc.) and
//    is typically in the hundreds of thousands - far smaller than the 1-5
//    million keys per list the client's data can contain. So a single GPU
//    cannot run one persistent kangaroo per input key simultaneously. Instead,
//    GenerateRndDistances()/Start() (single-target, TAME/WILD1/WILD2 seeding)
//    are replaced by LoadNextWindow(): it seeds ALL KangCnt slots as genuine
//    wild kangaroos from the NEXT batch of up to KangCnt candidates (drawn
//    round-robin from this GPU's assigned slice of List A ++ List B), runs
//    them for WindowRounds rounds, then rotates to the next batch, forever.
//
//    This is a scheduling change only, not an algorithm change: every emitted
//    distinguished point (DP) is inserted into the SAME persistent, shared
//    host-side DP database (see RCKangaroo.cpp) regardless of which window it
//    came from or when. A collision between two candidates is caught by that
//    database whenever BOTH of them have, at any point (possibly in different
//    windows, possibly far apart in wall-clock time), emitted a DP for the
//    same point - so correctness does not depend on them being active at the
//    same time. What the windowing changes is only how quickly each candidate
//    accumulates its own steps (it gets an even share of GPU time across
//    however many windows its list is split into).
//
//  - Seed distances are no longer forced even. The original single-target
//    design forced even jump/seed distances to support a halfRange-relative
//    mirror trick that only made sense for one known target. Here we have two
//    completely independent lists with arbitrary scalar parity, so distances
//    must be free to be odd or even or the true closest pair could turn out
//    to be unreachable if its distance happens to have the "wrong" parity.


#include <iostream>
#include "cuda_runtime.h"
#include "cuda.h"

#include "GpuKang.h"

cudaError_t cuSetGpuParams(TKparams Kparams, u64* _jmp2_table);
void CallGpuKernelGen(TKparams Kparams);
void CallGpuKernelABC(TKparams Kparams);
void CallGpuKernelLinear(TKparams Kparams);
void AddPointsToList(u32* data, int cnt, u64 ops_cnt);

//Optional rhythmic / fixed-linear-walk mode config, owned by RCKangaroo.cpp.
extern bool gLinearMode;
extern EcInt gAStep;            // A_step magnitude
extern EcInt gBStep;            // B_step magnitude
extern EcPoint gLinStepA_pnt;   // A_step * G
extern EcPoint gLinStepB_pnt;   // (-B_step) * G  (B_step*G with y negated)

int RCGpuKang::CalcKangCnt()
{
	Kparams.BlockCnt = mpCnt;
	Kparams.BlockSize = IsOldGpu ? 512 : 256;
	Kparams.GroupCnt = IsOldGpu ? 64 : 24;
	return Kparams.BlockSize* Kparams.GroupCnt* Kparams.BlockCnt;
}

//executes in main thread
bool RCGpuKang::Prepare(int _Range, int _DP, EcJMP* _EcJumps1, EcJMP* _EcJumps2, EcJMP* _EcJumps3)
{
	Range = _Range;
	DP = _DP;
	EcJumps1 = _EcJumps1;
	EcJumps2 = _EcJumps2;
	EcJumps3 = _EcJumps3;
	StopFlag = false;
	Failed = false;
	Candidates = NULL;
	CandidateCnt = 0;
	WindowCursor = 0;
	PrevWindowCursor = 0;
	WindowRounds = 1;
	PersistState = NULL;
	Seeded = NULL;
	HaveActiveWindow = false;
	u64 total_mem = 0;
	memset(dbg, 0, sizeof(dbg));
	memset(SpeedStats, 0, sizeof(SpeedStats));
	cur_stats_ind = 0;

	cudaError_t err;
	err = cudaSetDevice(CudaIndex);
	if (err != cudaSuccess)
		return false;

	Kparams.BlockCnt = mpCnt;
	Kparams.BlockSize = IsOldGpu ? BLOCK_SIZE_OLD_GPU : BLOCK_SIZE_NEW_GPU;
	Kparams.GroupCnt = IsOldGpu ? PNT_GROUP_OLD_GPU : PNT_GROUP_NEW_GPU;
	KangCnt = Kparams.BlockSize * Kparams.GroupCnt * Kparams.BlockCnt;
	Kparams.KangCnt = KangCnt;
	Kparams.DP = DP;
	Kparams.KernelA_LDS_Size = 64 * JMP_CNT + 16 * Kparams.BlockSize;
	Kparams.KernelB_LDS_Size = 64 * JMP_CNT;
	Kparams.KernelC_LDS_Size = 96 * JMP_CNT;
	Kparams.IsGenMode = false; //tames generation is not used by the closest-pair search

	Kparams.LinearMode = gLinearMode;
	if (gLinearMode)
	{
		memcpy(Kparams.LinStepA_x, gLinStepA_pnt.x.data, 32);
		memcpy(Kparams.LinStepA_y, gLinStepA_pnt.y.data, 32);
		memcpy(Kparams.LinStepB_x, gLinStepB_pnt.x.data, 32);
		memcpy(Kparams.LinStepB_y, gLinStepB_pnt.y.data, 32);
		memcpy(Kparams.LinStepA_d, gAStep.data, 24); // low 192 bits of A_step
		memcpy(Kparams.LinStepB_d, gBStep.data, 24); // low 192 bits of B_step
	}

//allocate gpu mem
	u64 size;
	if (!IsOldGpu)
	{
		//L2
		int L2size = Kparams.KangCnt * (3 * 32);
		total_mem += L2size;
		err = cudaMalloc((void**)&Kparams.L2, L2size);
		if (err != cudaSuccess)
		{
			printf("GPU %d, Allocate L2 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
			return false;
		}
		size = L2size;
		if (size > persistingL2CacheMaxSize)
			size = persistingL2CacheMaxSize;
		err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, size); // set max allowed size for L2
		//persisting for L2
		cudaStreamAttrValue stream_attribute;
		stream_attribute.accessPolicyWindow.base_ptr = Kparams.L2;
		stream_attribute.accessPolicyWindow.num_bytes = size;
		stream_attribute.accessPolicyWindow.hitRatio = 1.0;
		stream_attribute.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
		stream_attribute.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
		err = cudaStreamSetAttribute(NULL, cudaStreamAttributeAccessPolicyWindow, &stream_attribute);
		if (err != cudaSuccess)
		{
			printf("GPU %d, cudaStreamSetAttribute failed: %s\n", CudaIndex, cudaGetErrorString(err));
			return false;
		}
	}
	size = MAX_DP_CNT * GPU_DP_SIZE + 16;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.DPs_out, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate GpuOut memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = KangCnt * 96;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.Kangs, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate pKangs memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps1, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps1 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps2, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps1 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += JMP_CNT * 96;
	err = cudaMalloc((void**)&Kparams.Jumps3, JMP_CNT * 96);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate Jumps3 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = 2 * (u64)KangCnt * STEP_CNT;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.JumpsList, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate JumpsList memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * (16 * DPTABLE_MAX_CNT + sizeof(u32)); //we store 16bytes of X
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.DPTable, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate DPTable memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = mpCnt * Kparams.BlockSize * sizeof(u64);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.L1S2, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate L1S2 memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * MD_LEN * (2 * 32);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LastPnts, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LastPnts memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = (u64)KangCnt * MD_LEN * sizeof(u64);
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LoopTable, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LastPnts memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	total_mem += 1024;
	err = cudaMalloc((void**)&Kparams.dbg_buf, 1024);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate dbg_buf memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = sizeof(u32) * KangCnt + 8;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.LoopedKangs, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate LoopedKangs memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = sizeof(u32) * KangCnt;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.KangOrigin, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate KangOrigin memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	size = sizeof(u8) * KangCnt;
	total_mem += size;
	err = cudaMalloc((void**)&Kparams.NeedsGen, size);
	if (err != cudaSuccess)
	{
		printf("GPU %d Allocate NeedsGen memory failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	DPs_out = (u32*)malloc(MAX_DP_CNT * GPU_DP_SIZE);
	RndPnts = (TPointPriv*)malloc(KangCnt * 96);
	OriginBuf = (u32*)malloc(KangCnt * sizeof(u32));
	NeedsGenBuf = (u8*)malloc(KangCnt * sizeof(u8));

//jmp1
	u64* buf = (u64*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps1[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps1[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps1[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps1, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy Jumps1 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);
//jmp2
	buf = (u64*)malloc(JMP_CNT * 96);
	u64* jmp2_table = (u64*)malloc(JMP_CNT * 64);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps2[i].p.x.data, 32);
		memcpy(jmp2_table + i * 8, EcJumps2[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps2[i].p.y.data, 32);
		memcpy(jmp2_table + i * 8 + 4, EcJumps2[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps2[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps2, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy Jumps2 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);

	err = cuSetGpuParams(Kparams, jmp2_table);
	if (err != cudaSuccess)
	{
		free(jmp2_table);
		printf("GPU %d, cuSetGpuParams failed: %s!\r\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(jmp2_table);
//jmp3
	buf = (u64*)malloc(JMP_CNT * 96);
	for (int i = 0; i < JMP_CNT; i++)
	{
		memcpy(buf + i * 12, EcJumps3[i].p.x.data, 32);
		memcpy(buf + i * 12 + 4, EcJumps3[i].p.y.data, 32);
		memcpy(buf + i * 12 + 8, EcJumps3[i].dist.data, 32);
	}
	err = cudaMemcpy(Kparams.Jumps3, buf, JMP_CNT * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy Jumps3 failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	free(buf);

	printf("GPU %d: allocated %llu MB, %d kangaroos. OldGpuMode: %s\r\n", CudaIndex, total_mem / (1024 * 1024), KangCnt, IsOldGpu ? "Yes" : "No");
	return true;
}

void RCGpuKang::SetCandidates(const TCandidate* candidates, int cnt, int window_rounds)
{
	Candidates = candidates;
	CandidateCnt = cnt;
	WindowCursor = 0;
	PrevWindowCursor = 0;
	WindowRounds = (window_rounds > 0) ? window_rounds : 1;
	HaveActiveWindow = false;

	free(PersistState);
	free(Seeded);
	if (cnt > 0)
	{
		PersistState = (TPointPriv*)malloc((size_t)cnt * sizeof(TPointPriv));
		Seeded = (bool*)malloc((size_t)cnt * sizeof(bool));
		memset(Seeded, 0, (size_t)cnt * sizeof(bool));
	}
	else
	{
		//no candidates assigned to this GPU (e.g. its Prepare() failed and its
		//share was redistributed to the working GPUs) - nothing to allocate;
		//LoadNextWindow() bails out immediately whenever CandidateCnt is 0.
		PersistState = NULL;
		Seeded = NULL;
	}
}

void RCGpuKang::Release()
{
	free(Seeded);
	free(PersistState);
	free(NeedsGenBuf);
	free(OriginBuf);
	free(RndPnts);
	free(DPs_out);
	cudaFree(Kparams.NeedsGen);
	cudaFree(Kparams.KangOrigin);
	cudaFree(Kparams.LoopedKangs);
	cudaFree(Kparams.dbg_buf);
	cudaFree(Kparams.LoopTable);
	cudaFree(Kparams.LastPnts);
	cudaFree(Kparams.L1S2);
	cudaFree(Kparams.DPTable);
	cudaFree(Kparams.JumpsList);
	cudaFree(Kparams.Jumps3);
	cudaFree(Kparams.Jumps2);
	cudaFree(Kparams.Jumps1);
	cudaFree(Kparams.Kangs);
	cudaFree(Kparams.DPs_out);
	if (!IsOldGpu)
		cudaFree(Kparams.L2);
}

void RCGpuKang::Stop()
{
	StopFlag = true;
}

//Reads back the currently-active window's evolved (x,y,distance) and scatters
//it into PersistState using the SAME candidate mapping that window was seeded
//with (PrevWindowCursor), so those candidates can resume exactly where they
//left off next time they rotate back in. A failed readback just means those
//candidates re-seed fresh next time (wasted progress, not a correctness bug).
void RCGpuKang::SaveActiveWindow()
{
	if (!HaveActiveWindow)
		return;
	cudaError_t err = cudaMemcpy(RndPnts, Kparams.Kangs, KangCnt * 96, cudaMemcpyDeviceToHost);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy(Kangs D2H save) failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return;
	}
	for (int i = 0; i < KangCnt; i++)
		PersistState[(PrevWindowCursor + i) % CandidateCnt] = RndPnts[i];
}

//Seeds all KangCnt slots starting at Candidates[WindowCursor..], wrapping
//around the candidate pool as needed, then advances WindowCursor by KangCnt
//(mod CandidateCnt) for the next window. A candidate seeded for the first time
//gets a fresh small random distance (NOT forced even - see file header) plus
//its own point as KernelGen's start offset. A RETURNING candidate instead gets
//its exact saved state from PersistState uploaded directly and KernelGen skips
//it entirely (Kparams.NeedsGen=0), so its walk resumes rather than restarting.
//See file header for why this round-robin windowing is correctness-safe.
bool RCGpuKang::LoadNextWindow()
{
	if (Failed || !CandidateCnt)
		return false;

	cudaError_t err;
	err = cudaSetDevice(CudaIndex);
	if (err != cudaSuccess)
		return false;

	SaveActiveWindow();

	//NOTE: when CandidateCnt < KangCnt, the same candidate index occupies MULTIPLE
	//slots in this same window (i wraps around more than once). Seeded[] must only
	//reflect state from BEFORE this window - it is deliberately not updated until
	//after the whole loop, so a second occurrence of the same idx within this pass
	//still gets an (independent, harmless) fresh seed instead of reading
	//PersistState before SaveActiveWindow has ever written anything into it.
	for (int i = 0; i < KangCnt; i++)
	{
		int idx = (WindowCursor + i) % CandidateCnt;
		const TCandidate& c = Candidates[idx];
		if (!Seeded[idx])
		{
			EcInt d;
			//Linear mode starts every kangaroo exactly AT its candidate point with
			//distance 0 (no random offset, no KernelGen) - the deterministic walk
			//then advances it by the fixed step. Pseudorandom mode uses a random
			//seed distance that KernelGen turns into the actual start point.
			if (gLinearMode)
				d.SetZero();
			else
				d.RndBits(Range - 1);
			memcpy(RndPnts[i].priv, d.data, 24);
			u8 buf64[64];
			EcPoint p = c.p; //SaveToBuffer64 isn't const-qualified; copy out of the const candidate first
			p.SaveToBuffer64(buf64);
			memcpy(RndPnts[i].x, buf64, 64);
			NeedsGenBuf[i] = 1;
		}
		else
		{
			RndPnts[i] = PersistState[idx];
			NeedsGenBuf[i] = 0;
		}
		OriginBuf[i] = c.origin;
	}
	//now safe to mark everything touched this window as seeded, for future windows
	for (int i = 0; i < KangCnt; i++)
		Seeded[(WindowCursor + i) % CandidateCnt] = true;

	PrevWindowCursor = WindowCursor;
	WindowCursor = (WindowCursor + KangCnt) % CandidateCnt;
	HaveActiveWindow = true;

	//copy to gpu
	err = cudaMemcpy(Kparams.Kangs, RndPnts, KangCnt * 96, cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy(Kangs) failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	err = cudaMemcpy(Kparams.KangOrigin, OriginBuf, KangCnt * sizeof(u32), cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy(KangOrigin) failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}
	err = cudaMemcpy(Kparams.NeedsGen, NeedsGenBuf, KangCnt * sizeof(u8), cudaMemcpyHostToDevice);
	if (err != cudaSuccess)
	{
		printf("GPU %d, cudaMemcpy(NeedsGen) failed: %s\n", CudaIndex, cudaGetErrorString(err));
		return false;
	}

	//KernelGen computes start = privDistance*G + (per-slot candidate point loaded
	//above) for brand-new slots only; returning slots (NeedsGen=0) are untouched.
	//Linear mode skips it entirely: new slots already hold (candidate point,
	//distance 0) and returning slots already hold their exact persisted state,
	//so no start-point computation is needed.
	if (!Kparams.LinearMode)
		CallGpuKernelGen(Kparams);

	err = cudaMemset(Kparams.L1S2, 0, mpCnt * Kparams.BlockSize * 8);
	if (err != cudaSuccess)
		return false;
	cudaMemset(Kparams.dbg_buf, 0, 1024);
	cudaMemset(Kparams.LoopTable, 0, KangCnt * MD_LEN * sizeof(u64));
	return true;
}

extern u32 gTotalErrors;

//executes in separate thread
void RCGpuKang::Execute()
{
	cudaSetDevice(CudaIndex);

	//Give this thread's RNG (now thread_local, see Ec.cpp) its own distinct seed,
	//independent of the main thread and every other GPU worker thread. XOR-ing in
	//CudaIndex guarantees distinct seeds across GPU threads even if they all start
	//within the same millisecond (GetTickCount64() resolution).
	SetRndSeed(GetTickCount64() ^ ((u64)CudaIndex * 0x9E3779B97F4A7C15ull));

	cudaError_t err;
	while (!StopFlag)
	{
		//Once every candidate already fits in the resident window (CandidateCnt <=
		//KangCnt), there is nothing left to rotate to - every candidate is already
		//active in some slot. Re-seeding here would only reshuffle which physical
		//slot holds which already-active candidate, at real O(KangCnt) transfer and
		//host-loop cost, for zero benefit - pure waste, not required by the search.
		//So only pay that cost again if there's an actual new batch to bring in.
		if (!HaveActiveWindow || (CandidateCnt > KangCnt))
		{
			if (!LoadNextWindow())
			{
				gTotalErrors++;
				break;
			}
		}

		for (int round = 0; (round < WindowRounds) && !StopFlag; round++)
		{
			u64 t1 = GetTickCount64();
			cudaMemset(Kparams.DPs_out, 0, 4);
			cudaMemset(Kparams.DPTable, 0, KangCnt * sizeof(u32));
			cudaMemset(Kparams.LoopedKangs, 0, 8);
			if (Kparams.LinearMode)
				CallGpuKernelLinear(Kparams); //fixed-step deterministic walk
			else
				CallGpuKernelABC(Kparams);    //pseudorandom SOTA kangaroo
			int cnt;
			err = cudaMemcpy(&cnt, Kparams.DPs_out, 4, cudaMemcpyDeviceToHost);
			if (err != cudaSuccess)
			{
				printf("GPU %d, CallGpuKernel failed: %s\r\n", CudaIndex, cudaGetErrorString(err));
				gTotalErrors++;
				StopFlag = true;
				break;
			}

			if (cnt >= MAX_DP_CNT)
			{
				cnt = MAX_DP_CNT;
				printf("GPU %d, gpu DP buffer overflow, some points lost, increase DP value!\r\n", CudaIndex);
			}
			u64 pnt_cnt = (u64)KangCnt * STEP_CNT;

			if (cnt)
			{
				err = cudaMemcpy(DPs_out, Kparams.DPs_out + 4, cnt * GPU_DP_SIZE, cudaMemcpyDeviceToHost);
				if (err != cudaSuccess)
				{
					gTotalErrors++;
					StopFlag = true;
					break;
				}
				AddPointsToList(DPs_out, cnt, (u64)KangCnt * STEP_CNT);
			}

#ifdef DEBUG_MODE
			//loop-size histogram, only meaningful for debugging - not read anywhere
			//in a normal build, so skip the synchronous D2H copy outside DEBUG_MODE
			cudaMemcpy(dbg, Kparams.dbg_buf, 1024, cudaMemcpyDeviceToHost);
#endif

			u64 t2 = GetTickCount64();
			u64 tm = t2 - t1;
			if (!tm)
				tm = 1;
			int cur_speed = (int)(pnt_cnt / (tm * 1000));

			SpeedStats[cur_stats_ind] = cur_speed;
			cur_stats_ind = (cur_stats_ind + 1) % STATS_WND_SIZE;
		}
	}

	Release();
}

int RCGpuKang::GetStatsSpeed()
{
	int res = SpeedStats[0];
	for (int i = 1; i < STATS_WND_SIZE; i++)
		res += SpeedStats[i];
	return res / STATS_WND_SIZE;
}
