/* Standalone NFC verification against Python unicodedata. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../tok.h"

static int check(const char *name,const unsigned char *in,int in_len,
                 const unsigned char *want,int want_len){
    int got_len=0;
    char *got=tk_nfc_normalize((const char*)in,in_len,&got_len);
    if(!got){ printf("FAIL %s: normalize returned NULL\n",name); return 1; }
    int ok=got_len==want_len && !memcmp(got,want,(size_t)want_len);
    if(!ok){
        printf("FAIL %s: got",name);
        for(int i=0;i<got_len;i++)printf(" %02X",(unsigned char)got[i]);
        printf(" want");
        for(int i=0;i<want_len;i++)printf(" %02X",want[i]);
        printf("\n");
    }
    free(got);
    return ok?0:1;
}

int main(void){
    int fails=0;
    static const unsigned char in0[]={0x65,0xCC,0x81};
    static const unsigned char out0[]={0xC3,0xA9};
    fails+=check("case0",in0,sizeof(in0),out0,sizeof(out0));
    static const unsigned char in1[]={0x41,0xCC,0x8A};
    static const unsigned char out1[]={0xC3,0x85};
    fails+=check("case1",in1,sizeof(in1),out1,sizeof(out1));
    static const unsigned char in2[]={0xE1,0x84,0x80,0xE1,0x85,0xA1,0xE1,0x86,0xA8};
    static const unsigned char out2[]={0xEA,0xB0,0x81};
    fails+=check("case2",in2,sizeof(in2),out2,sizeof(out2));
    static const unsigned char in3[]={0xE0,0xA4,0x95,0xE0,0xA4,0xBC};
    static const unsigned char out3[]={0xE0,0xA4,0x95,0xE0,0xA4,0xBC};
    fails+=check("case3",in3,sizeof(in3),out3,sizeof(out3));
    static const unsigned char in4[]={0x61,0xCC,0xA3,0xCC,0x81};
    static const unsigned char out4[]={0xE1,0xBA,0xA1,0xCC,0x81};
    fails+=check("case4",in4,sizeof(in4),out4,sizeof(out4));
    static const unsigned char in5[]={0xD9,0x85,0xD9,0x8E};
    static const unsigned char out5[]={0xD9,0x85,0xD9,0x8E};
    fails+=check("case5",in5,sizeof(in5),out5,sizeof(out5));
    static const unsigned char in6[]={0xC3,0x85,0xCC,0x81};
    static const unsigned char out6[]={0xC7,0xBA};
    fails+=check("case6",in6,sizeof(in6),out6,sizeof(out6));
    static const unsigned char in7[]={0x6F,0xCC,0x88,0xCC,0x81};
    static const unsigned char out7[]={0xC3,0xB6,0xCC,0x81};
    fails+=check("case7",in7,sizeof(in7),out7,sizeof(out7));
    static const unsigned char in8[]={0xC4,0xB0,0xCC,0x87};
    static const unsigned char out8[]={0xC4,0xB0,0xCC,0x87};
    fails+=check("case8",in8,sizeof(in8),out8,sizeof(out8));
    static const unsigned char in9[]={0xE1,0xBA,0x9B,0xCC,0xA3};
    static const unsigned char out9[]={0xE1,0xBA,0x9B,0xCC,0xA3};
    fails+=check("case9",in9,sizeof(in9),out9,sizeof(out9));
    printf("NFC: %d/%d cases passed\n",10-fails,10);
    return fails?1:0;
}
