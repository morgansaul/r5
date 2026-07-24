// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#pragma once 

#pragma warning(disable : 4996)

typedef unsigned long long u64;
typedef long long i64;
typedef unsigned int u32;
typedef int i32;
typedef unsigned short u16;
typedef short i16;
typedef unsigned char u8;
typedef char i8;



#define MAX_GPU_CNT			32

//must be divisible by MD_LEN
#define STEP_CNT			1000

#define JMP_CNT				512

//can be 8, 16, 24, 32
#define PNT_GROUP_NEW_GPU	24
//can be 8, 16, 24, 32, 40, 48, 56, 64
#define PNT_GROUP_OLD_GPU	64

#define BLOCK_SIZE_NEW_GPU	256
#define BLOCK_SIZE_OLD_GPU	512
 
//use different options for cards older than RTX 40xx
#ifdef __CUDA_ARCH__
#if __CUDA_ARCH__ < 890
#define OLD_GPU
#endif
#ifdef OLD_GPU
#define BLOCK_SIZE			BLOCK_SIZE_OLD_GPU		
#define PNT_GROUP_CNT		PNT_GROUP_OLD_GPU	
#else
#define BLOCK_SIZE			BLOCK_SIZE_NEW_GPU	
#define PNT_GROUP_CNT		PNT_GROUP_NEW_GPU
#endif
#else //CPU, fake values
#define BLOCK_SIZE			BLOCK_SIZE_OLD_GPU
#define PNT_GROUP_CNT		PNT_GROUP_OLD_GPU
#endif

#define GPU_DP_SIZE			48
#define MAX_DP_CNT			(256 * 1024)

#define JMP_MASK			(JMP_CNT-1)

#define DPTABLE_MAX_CNT		16

#define MAX_CNT_LIST		(512 * 1024)

#define DP_FLAG				0x8000
#define INV_FLAG			0x4000
#define JMP2_FLAG			0x2000

#define MD_LEN				10

//#define DEBUG_MODE

//gpu kernel parameters
struct TKparams
{
	u64* Kangs;
	u32 KangCnt;
	u32 BlockCnt;
	u32 BlockSize;
	u32 GroupCnt;
	u64* L2;
	u64 DP;
	u32* DPs_out;
	u64* Jumps1; //x(32b), y(32b), d(32b)
	u64* Jumps2; //x(32b), y(32b), d(32b)
	u64* Jumps3; //x(32b), y(32b), d(32b)
	u64* JumpsList; //list of all performed jumps, grouped by warp(32) every 8 groups (from PNT_GROUP_CNT). Each jump is 2 bytes: 10bit jump index + flags: INV_FLAG, DP_FLAG, JMP2_FLAG
	u32* DPTable;
	u32* L1S2;
	u64* LastPnts;
	u64* LoopTable;
	u32* dbg_buf;
	u32* LoopedKangs;
	bool IsGenMode; //tames generation mode
	u32* KangOrigin; //two-list wild/wild closest-pair search: per-slot origin id of
	                 //whichever input public key currently occupies that kangaroo slot.
	                 //bit31 = list (0=A, 1=B), bits0..30 = index of the key within that list.
	                 //Written by BuildDP() into every emitted DP record so the host can
	                 //trace a collision back to the two original compressed public keys.
	u8* NeedsGen;    //per-slot flag for KernelGen: 1 = brand-new candidate, compute its
	                 //start point (small random distance)*G + candidate point. 0 = a
	                 //returning candidate whose exact prior (x,y,distance) was already
	                 //uploaded into Kangs by the host - KernelGen must leave it untouched
	                 //so its walk resumes instead of restarting.

	//Optional rhythmic / fixed-linear-walk mode (-linear). When LinearMode is
	//true, KernelLinear replaces KernelA/B/C: every List-A kangaroo steps by a
	//fixed +A_step each jump and every List-B kangaroo by a fixed -B_step, with
	//no pseudorandom jump table and no loop-handling machinery (a monotonic
	//linear walk cannot form cycles). These fields hold the precomputed step
	//points/distances; they are ignored entirely when LinearMode is false.
	bool LinearMode;
	u64 LinStepA_x[4]; //  A_step * G     (EC point added to a List-A kangaroo each step)
	u64 LinStepA_y[4];
	u64 LinStepB_x[4]; // (-B_step) * G   (EC point added to a List-B kangaroo each step => subtracts B_step)
	u64 LinStepB_y[4];
	u64 LinStepA_d[3]; //  A_step         (added to a List-A kangaroo's accumulated distance each step)
	u64 LinStepB_d[3]; //  B_step         (subtracted from a List-B kangaroo's accumulated distance each step)

	u32 KernelA_LDS_Size;
	u32 KernelB_LDS_Size;
	u32 KernelC_LDS_Size;	
};

