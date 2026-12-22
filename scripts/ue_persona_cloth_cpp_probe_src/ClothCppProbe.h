#pragma once

#include "CoreMinimal.h"
#include "Commandlets/Commandlet.h"
#include "ClothCppProbe.generated.h"

UCLASS()
class UClothCppProbeCommandlet : public UCommandlet
{
	GENERATED_BODY()

public:
	virtual int32 Main(const FString& Params) override;
};
