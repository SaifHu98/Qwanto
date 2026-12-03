
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../tok.h"
static unsigned long long h=1469598103934665603ULL;
static void put(const unsigned char*p,int n){ for(int i=0;i<n;i++){h^=p[i];h*=1099511628211ULL;} h^=0xFF;h*=1099511628211ULL; }
int main(void){
    for(uint32_t cp=0;cp<0x110000;cp++){
        if(cp>=0xD800&&cp<=0xDFFF) continue;
        char raw[4]; int rn=u8_put(raw,cp);
        int on=0; char *out=tk_nfc_normalize(raw,rn,&on);
        if(!out){fprintf(stderr,"null at %X\n",cp);return 2;}
        put((const unsigned char*)out,on); free(out);
    }
    printf("%016llx\n",h); return 0;
}
